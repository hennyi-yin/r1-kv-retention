"""Independent offline T2 B5 replay of #17/#18. No inference, optimization or changed tests.

Restore the authenticated T1 release, materialize only the frozen final data,
then run this script. Native checkpoint/journal verification is a separate
strict Windows/PyTorch CPU step; its receipt and complete log are retained.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import t3_v3_analysis as A
import t3_v3_report as Report
import t3_v3_run as V
from t3.common import load_json, read_jsonl, obj_hash, dump_json

PR17 = "3d580b6872cd4f7fd8d777bab1176a38231d5df3"
PR18 = "93d1ce51cce092d37fb32cb9e68e2b16f26ea08c"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""): h.update(chunk)
    return h.hexdigest()


def cost_replay(cost):
    ledger = load_json(cost / "manifest.json")
    groups, warmups = defaultdict(list), 0
    for entry in ledger["cells"].values():
        assert entry["status"] == "success" and sha(cost / entry["result_file"]) == entry["result_sha256"]
        data = load_json(cost / entry["result_file"])
        if entry["cell"]["warmup"]:
            warmups += 1
            continue
        r = data["row"]
        groups[(r["task_id"], r["method_id"], r["training_stage"] or "", r["training_setting"] or "",
                r["schedule_id"] or "")].append(r)
    table = list(csv.DictReader((cost / "cost_table.csv").open(encoding="utf-8", newline="")))
    published = list(csv.DictReader((ROOT / "artifacts/t1_delivery_20261209/costs/by_task_role_schedule.csv").open(encoding="utf-8", newline="")))
    assert table == published and len(table) == 114 and warmups == 214
    fields = {"median_total_ms": ("timings_ms", "total"), "median_policy_ms": ("timings_ms", "policy"),
              "median_compaction_ms": ("timings_ms", "compaction"),
              "median_forward_prefix_ms": ("timings_ms", "forward_prefix"),
              "median_forward_answer_ms": ("timings_ms", "forward_answer")}
    for row in table:
        key = tuple(row[k] for k in ["task", "method", "stage", "regime", "schedule"])
        rs = groups[key]
        values = {k: statistics.median(r[a][b] for r in rs) for k, (a, b) in fields.items()}
        values.update(episodes=len(rs),
                      max_resident_KV_MiB=max(r["peak_resident_kv_bytes"] for r in rs) / 2**20,
                      max_transient_append_KV_MiB=max(r["peak_transient_append_kv_bytes"] for r in rs) / 2**20,
                      max_GPU_allocated_GiB=max(r["peak_gpu_allocated_bytes"] for r in rs) / 2**30,
                      max_incremental_GPU_MiB=max(r["peak_gpu_allocated_bytes"] - r["base_gpu_allocated_bytes"] for r in rs) / 2**20,
                      max_GPU_reserved_GiB=max(r["peak_gpu_reserved_bytes"] for r in rs) / 2**30)
        for k, value in values.items(): assert math.isclose(float(row[k]), value, rel_tol=1e-12, abs_tol=1e-12), (key, k)
        assert row["policy_seeds"] == ",".join(map(str, sorted({r["policy_seed"] for r in rs if r["policy_seed"] is not None})))
    assert sum(map(len, groups.values())) == 856
    return {"table_rows": len(table), "measured": 856, "warmups": warmups, "numerical_mismatches": 0}


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    proof = load_json(ROOT / "artifacts/t3_v3/final/provenance.json")
    for name, digest in proof["outputs_sha256"].items(): assert "sha256:" + sha(ROOT / name) == digest, name
    print("All 13 T3 artifact hashes verified", flush=True)
    manifest = load_json(ROOT / "artifacts/t1_delivery_20261209/manifest.json")
    for name, digest in manifest["sources"].items(): assert sha(ROOT / name) == digest, name
    final = ROOT / manifest["paths"]["final"]
    labels = [ROOT / p for p in proof["labels_sha256"]]
    # V.cmd_score checks the canonical frozen labels, context hashes and plan_id.
    scored = out / "rescored.jsonl"
    V.cmd_score(SimpleNamespace(plan=ROOT / "artifacts/t3_v3/final_plan.json",
                               results=sorted(final.glob("shard_*/results.jsonl")), output=scored))
    assert "sha256:" + sha(scored) == proof["b3_reaudit"]["t1_scored_sha256"] == "sha256:" + sha(final / "scored.jsonl")
    print("Raw predictions independently rescored: byte-identical 20,544 rows", flush=True)
    configs = {p.name: load_json(p) for p in final.glob("shard_*/run_config_*.json")}
    for name, digest in proof["run_configs_sha256"].items():
        paths = list(final.glob("shard_*/" + name)); assert len(paths) == 1 and "sha256:" + sha(paths[0]) == digest
    plan, jobs = V.load_plan(ROOT / "artifacts/t3_v3/final_plan.json")
    rows = read_jsonl(scored)
    coverage = V.coverage(plan, jobs, rows, configs)
    assert not any(coverage.values()) and len(rows) == len(jobs) == 20544 and len(configs) == 12
    assert all(r["split"] == "final" and r["plan_id"] == plan["plan_id"] and not r.get("pilot_substitute") for r in rows)
    spec = load_json(A.SPEC); assert obj_hash(spec) == proof["analysis_spec_sha256_canonical"]
    print("Coverage, plan/spec bindings, all seeds and 12 run configs verified; replaying frozen statistics", flush=True)
    analysis = A.analyze(rows, configs, spec)
    assert analysis == load_json(ROOT / "artifacts/t3_v3/final/analysis.json"), "Frozen full analysis differs"
    dump_json(out / "analysis.json", analysis)
    print("Complete 10,000-resample analysis reproduces exactly", flush=True)
    Report.build(SimpleNamespace(spec=str(A.SPEC), summary=str(out / "analysis.json"), scored=[str(scored)],
                                 scope="final", output=str(out / "report"), per_group=2, labels=list(map(str, labels))))
    for name in ["tables.md", "failure_examples.jsonl", "failure_examples.md"]:
        assert sha(out / "report" / name) == sha(ROOT / "artifacts/t3_v3/final/report" / name), name
    ms = importlib.util.spec_from_file_location("failure_driver", ROOT / "artifacts/t3_v3/final/drivers/failure_analysis.py")
    F = importlib.util.module_from_spec(ms); ms.loader.exec_module(F)
    decomp = F.decomposition(rows)
    examples = [e for e in read_jsonl(out / "report/failure_examples.jsonl") if "annotation" in e]
    notes = F.annotate(examples, rows)
    assert decomp == load_json(ROOT / "artifacts/t3_v3/final/evidence_decomposition.json")
    assert notes == read_jsonl(ROOT / "artifacts/t3_v3/final/failure_annotations.jsonl")
    assert F.markdown(decomp, notes) == (ROOT / "artifacts/t3_v3/final/failure_analysis.md").read_text(encoding="utf-8")
    print("All 1,152 failure cells and 89 annotations reproduced", flush=True)
    costs = cost_replay(ROOT / manifest["paths"]["cost"])
    print("All 114 system-cost rows recomputed from 856 observations", flush=True)
    receipt = {"scope": "T2 B5 independent CPU replay, no model execution", "pass": True,
               "reviewed_pr17_head": PR17, "reviewed_pr18_head": PR18,
               "frozen_sources": len(manifest["sources"]), "artifact_hashes": len(proof["outputs_sha256"]),
               "rows": len(rows), "scored_sha256": sha(scored), "run_configs": len(configs),
               "coverage": coverage, "analysis_exact": True, "tables_and_failure_templates_byte_identical": True,
               "failure_cells": len(read_jsonl(out / "report/failure_examples.jsonl")), "sampled_annotations": len(notes),
               "system_cost_replay": costs,
               "label_canonical_hashes_checked_by_scorer": True,
               "label_compressed_hashes_identical": all("sha256:" + sha(p) == proof["labels_sha256"][p.relative_to(ROOT).as_posix()] for p in labels),
               "driver_sha256": sha(Path(__file__))}
    dump_json(out / "replay_receipt.json", receipt)
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT / "results/t2_b5/replay")
    main(p.parse_args().output)
