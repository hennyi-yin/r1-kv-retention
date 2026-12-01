"""Prepare, gate, execute, resume, and audit the shared T1 CUDA queue."""
import argparse
from dataclasses import asdict
import gc
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import time

import torch
import transformers
from r1_common import ROOT, MODEL_ID, MODEL_REVISION
from t1.gates import engineering
from t1.policies import load_checkpoint
from t1.queue import execute, file_hash, write_atomic
from t1.runtime import VERSION, content_hash, load_model, run, validate_case, validate_labels
from t1.schedules import digest, standard_plans, check_pair
from t2v2.tasks import score, synthetic
from t2_runtime import Case


def read_rows(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as file:
        return [json.loads(s) for s in file if s.strip()]


def source_hashes():
    files = [*sorted((ROOT/"scripts/t1").glob("*.py")), *sorted((ROOT/"scripts/t2v2").glob("*.py")),
             *sorted((ROOT/"scripts/t2").glob("*.py")), ROOT/"scripts/t2_policy.py", ROOT/"scripts/t1_run.py",
             ROOT/"scripts/r1_common.py", ROOT/"scripts/r1_feasibility.py"]
    return {str(p.relative_to(ROOT)).replace("\\", "/"): file_hash(p) for p in files}


def make_cells(cases, policy_ids, schedules, repeats, seed=31415):
    measured = []
    for case in cases:
        for policy_id in policy_ids:
            method = policy_id if policy_id in ["sink_recent", "k_norm", "random", "full_cache"] else "rl"
            for schedule in (["fixed_512"] if method == "full_cache" else schedules):
                for repeat in range(repeats):
                    measured.append({"case_id": case["case_id"], "policy_id": policy_id, "method_id": method,
                                     "schedule_id": schedule, "repeat": repeat, "phase": "measurement"})
    random.Random(seed).shuffle(measured)
    warm = [{"case_id": cases[0]["case_id"], "policy_id": pid,
             "method_id": pid if pid in ["sink_recent", "k_norm", "random", "full_cache"] else "rl",
             "schedule_id": schedule, "repeat": 0, "phase": "warmup"}
            for pid in policy_ids for schedule in (["fixed_512"] if pid == "full_cache" else schedules)]
    return warm+measured


def prepare(destination):
    destination = Path(destination)
    if destination.exists():
        raise ValueError("Fresh prepared-input directory required")
    destination.mkdir(parents=True)
    src = ROOT/"artifacts/t2_v1/data"
    cases = read_rows(src/"validation_cases.jsonl.gz")[:3]
    labels = read_rows(src/"validation_labels.jsonl.gz")[:3]
    for name, rows in [("cases", cases), ("labels", labels)]:
        (destination/f"{name}.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows), encoding="utf-8")
    registry = json.loads((ROOT/"artifacts/t2_v1/checkpoint_index.json").read_text())
    policy_ids = [r["policy_id"] for r in registry["checkpoints"] if r["role"] == "main"]
    schedules = ["fixed_256", "fixed_448", "fixed_512", "early_drop", "late_drop"]
    spec = {"dataset_id": "t2-cuda-bridge-validation-profiling-three-cases", "cases": str((destination/"cases.jsonl").relative_to(ROOT)).replace("\\", "/"),
            "labels": str((destination/"labels.jsonl").relative_to(ROOT)).replace("\\", "/"),
            "checkpoint_index": "artifacts/t2_v1/checkpoint_index.json", "checkpoint_base": "artifacts/t2_v1",
            "policy_ids": policy_ids+["sink_recent", "k_norm", "random", "full_cache"],
            "schedules": schedules, "repeats": 2, "order_seed": 31415, "baseline_seed": 814,
            "precision": "bf16", "profile": True, "allow_final": False,
            "measurement_protocol": "warmup-per-policy-schedule-empty-cache-before-cell-sync-per-component-v1"}
    write_atomic(destination/"spec.json", spec)
    write_atomic(destination/"schedule_catalog.json", {str(length): standard_plans(length) for length in [695,1024,1025,2048]})
    write_atomic(destination/"pair_checks.json", {str(length): check_pair(standard_plans(length)["early_drop"], standard_plans(length)["late_drop"]) for length in [695,1024,1025,2048]})
    return spec


def assets(model_dir):
    if model_dir is None:
        return {"pinned_hub_revision": MODEL_REVISION}
    expected = json.loads((ROOT/"artifacts/t2_v1/diagnostics/t2_model_verification.json").read_text())
    files = []
    for item in expected["weights"]:
        actual = file_hash(Path(model_dir)/item["name"])
        if actual != item["expected_lfs_sha256"]:
            raise ValueError("Local weights do not match pinned Hugging Face revision")
        files.append({"name": item["name"], "sha256": actual})
    return {"pinned_verified_weights": files, "tokenizer_files": {p.name: file_hash(p) for p in Path(model_dir).glob("*.json")}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["prepare", "gate", "execute"])
    ap.add_argument("--spec", default="configs/t1/benchmark/spec.json")
    ap.add_argument("--output", required=True)
    ap.add_argument("--model-dir", default=os.environ.get("R1_MODEL_DIR"))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--gate", default="results/t1_gate_v1/gate.json")
    args = ap.parse_args()
    if args.mode == "prepare":
        print(json.dumps(prepare(ROOT/args.output))); return
    spec = json.loads((ROOT/args.spec).read_text(encoding="utf-8"))
    cases, labels = read_rows(ROOT/spec["cases"]), read_rows(ROOT/spec["labels"])
    for case in cases: validate_case(case, spec["allow_final"])
    by_label = validate_labels(cases, labels)
    by_case = {c["case_id"]: c for c in cases}
    if len(by_case) != len(cases): raise ValueError("Case IDs must be unique within one dataset namespace")
    model_assets = assets(args.model_dir)
    model, tok = load_model(spec["precision"], args.model_dir)
    index = json.loads((ROOT/spec["checkpoint_index"]).read_text())
    registry = {p["policy_id"]: p for p in index["checkpoints"]}
    policies, checkpoint_meta = {}, {}
    for policy_id in spec["policy_ids"]:
        if policy_id in ["sink_recent", "k_norm", "random", "full_cache"]: continue
        entry = registry[policy_id]
        path = ROOT/spec["checkpoint_base"]/entry["checkpoint"]
        if file_hash(path) != entry["checkpoint_sha256"]: raise ValueError("Checkpoint digest mismatch")
        policies[policy_id], checkpoint_meta[policy_id] = load_checkpoint(path, spec["precision"])
        checkpoint_meta[policy_id]["sha256"] = file_hash(path)
    provenance = {"runtime": VERSION, "source_hashes": source_hashes(), "spec_sha256": digest(spec),
        "cases_sha256": file_hash(ROOT/spec["cases"]), "labels_sha256": file_hash(ROOT/spec["labels"]),
        "checkpoint_index_sha256": file_hash(ROOT/spec["checkpoint_index"]), "checkpoints": checkpoint_meta,
        "model_assets": model_assets, "model_id": MODEL_ID, "model_revision": MODEL_REVISION,
        "precision": spec["precision"], "torch": str(torch.__version__), "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(), "cuda_runtime": torch.version.cuda}
    output = ROOT/args.output
    if args.mode == "gate":
        if output.exists(): raise ValueError("Fresh gate directory required")
        policy = next(iter(policies.values()))
        result, records = engineering(model, tok, cases[0], policy)
        write_atomic(output/"gate.json", {**result, "provenance": provenance})
        write_atomic(output/"episodes.json", records)
        print(json.dumps({k:v for k,v in result.items() if k != "comparisons"})); return
    gate = json.loads((ROOT/args.gate).read_text())
    gate_keys = ["source_hashes", "precision", "model_assets", "model_revision", "gpu", "torch", "transformers", "cuda_runtime"]
    if not gate["pass"] or any(gate["provenance"][key] != provenance[key] for key in gate_keys):
        raise ValueError("Missing/stale T1 engineering gate")
    cells = make_cells(cases, spec["policy_ids"], spec["schedules"], spec["repeats"], spec["order_seed"])
    completed = 0
    source_saved = False
    def callback(cell):
        nonlocal completed, source_saved
        if not source_saved:
            for name in provenance["source_hashes"]:
                target = output/"source"/name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT/name, target)
            source_saved = True
        case = by_case[cell["case_id"]]
        policy = policies.get(cell["policy_id"])
        gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache()
        row, _, _ = run(model, tok, case, cell["schedule_id"], cell["method_id"], policy,
                        synchronized_timing=spec["profile"], allow_final=spec["allow_final"], baseline_seed=spec["baseline_seed"])
        row.update(**cell, policy_seed=checkpoint_meta.get(cell["policy_id"], {}).get("policy_seed"),
            checkpoint_family=checkpoint_meta.get(cell["policy_id"], {}).get("checkpoint_family"),
            checkpoint_sha256=checkpoint_meta.get(cell["policy_id"], {}).get("sha256"),
            training_setting=checkpoint_meta.get(cell["policy_id"], {}).get("training_setting"),
            prediction=row["prediction_raw"], dataset_id=spec["dataset_id"],
            source_sha256=digest(provenance["source_hashes"]), model_revision=MODEL_REVISION,
            code_commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip())
        row["exact_match"] = bool(score(row["prediction_raw"], by_label[case["case_id"]]["gold_aliases"], case["task_id"]))
        completed += 1
        if completed % 12 == 0: print(json.dumps({"cells_executed": completed, "expected": len(cells), "last": cell}), flush=True)
        return row
    ledger, completion = execute(output, cells, provenance, callback, args.resume)
    if source_hashes() != provenance["source_hashes"]: raise RuntimeError("Source changed during queue")
    print(json.dumps(completion), flush=True)
    if not completion["pass"]: raise RuntimeError("Queue contains failed cells; inspect manifest before retry")


if __name__ == "__main__": main()
