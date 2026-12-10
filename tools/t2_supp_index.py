"""Audit supplementary runs into the existing T2/T3 main/ablation index format.

This is an offline reader of the unchanged v3.1 training journal. It neither
trains nor selects checkpoints. Missing, mock, unpaired or stale runs fail both
indexes, because T3 consumes the files separately. No partial-cohort release.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import pickle

import torch
import t2_supp_train as T
from t2.protocol import MODEL_REVISION, digest
from t2v2.training import file_hash
from t2v3.audit import verify_run
from t2v3.contract import VERSION
from t2v3.storage import TRAINER_VERSION


def audit(runs_dir, *, origin="new", freeze=None, gate=None):
    matrix = T.verify_matrix()
    if origin not in ("new", "reused"):
        raise ValueError("origin must be new or reused")
    if origin == "new" and (freeze is None or gate is None):
        raise ValueError("New runs require their supplementary freeze and gate")
    jobs = [j for j in matrix["jobs"] if j["origin"] ==
            ("new_training" if origin == "new" else "reuse_original")]
    # Check bindings even if every run is missing, before reading any checkpoint.
    if origin == "new":
        for j in jobs:
            T.checked_job(freeze, gate, T.ROOT / j["config_path"])
    reference = T.load_json(T.ROOT / matrix["parent_training_freeze"])["pilot_index"]["checkpoints"][0]["backend"]
    indexes = {stage: {"schema_version": VERSION, "trainer_version": TRAINER_VERSION,
                       "stage": stage, "expected": sum(j["stage"] == stage for j in jobs),
                       "checkpoints": []} for stage in ("main", "ablation")}
    identities, initial, cohort_issues = set(), defaultdict(list), []
    for job in jobs:
        c = job["config"]
        folder = Path(runs_dir) / c["run_id"]
        row = {"run_id": c["run_id"], "checkpoint_id": c["run_id"] + "-best",
               "training_setting": c["regime"], "policy_seed": c["policy_seed"],
               "status": "missing", "issues": []}
        if folder.exists():
            try:
                verified = verify_run(folder, c, require_current=True)
                manifest, integrity = verified["manifest"], verified["integrity"]
                backend = manifest["backend"]
                if (manifest["status"] != "complete" or not integrity.get("pass")
                        or not integrity.get("real_model") or backend.get("mock_NOT_LLM")
                        or backend.get("backend") != "qwen_cuda" or backend.get("precision") != "bf16"
                        or backend.get("model_revision") != MODEL_REVISION):
                    raise ValueError("Complete real CUDA BF16 training required; mock/CPU is not evidence")
                for key in ("gpu", "torch", "transformers", "verified_model_assets", "environment_contract"):
                    if backend.get(key) != reference.get(key):
                        raise ValueError("Original/new training environment differs: " + key)
                if origin == "new" and backend.get("gate_sha256") != T.sha(gate):
                    raise ValueError("Run was not recorded against the supplied supplementary gate")
                hashes = {name: file_hash(folder / (name + ".pt")) for name in ("initial", "best", "final")}
                if origin == "reused" and any(hashes[name] != job["reused_checkpoint"][
                        "checkpoint_sha256" if name == "best" else name + "_checkpoint_sha256"]
                        for name in hashes):
                    raise ValueError("Reused checkpoint differs from the frozen original delivery")
                signature = digest({"backend": backend, "source": manifest["source"],
                                    "data": manifest["data_artifacts"], "bank": manifest["case_bank_sha256"],
                                    "projection": verified["best"]["projection_sha256"]})
                identities.add(signature)
                initial[c["policy_seed"]].append((c["run_id"], verified["initial"]["policy"]))
                row.update(status="complete", checkpoint_path=str((folder / "best.pt").resolve()),
                           checkpoint_sha256=hashes["best"], config_sha256=digest(c),
                           selection_update=verified["best"]["completed_updates"],
                           selection_metric="strict_generated_code_EM", backend=backend,
                           initial_checkpoint_path=str((folder / "initial.pt").resolve()),
                           initial_checkpoint_sha256=hashes["initial"],
                           final_checkpoint_path=str((folder / "final.pt").resolve()),
                           final_checkpoint_sha256=hashes["final"])
            except (ValueError, KeyError, OSError, RuntimeError, EOFError, TypeError, pickle.UnpicklingError) as error:
                row.update(status="incomplete_or_invalid", issues=[str(error)])
        indexes[job["stage"]]["checkpoints"].append(row)
    if len(identities) > 1:
        cohort_issues.append("Environment/source/data/bank/projection differ across the cohort")
    pairing = {}
    for seed in sorted({j["seed"] for j in jobs}):
        runs = initial[seed]
        same = len(runs) == 4 and all(set(w) == set(runs[0][1]) and
                all(torch.equal(w[k], runs[0][1][k]) for k in w) for _, w in runs[1:])
        pairing[str(seed)] = {"runs": [r for r, _ in runs], "four_groups_identical_initial_weights": same}
        if not same:
            cohort_issues.append(f"Seed {seed}: four complete groups with identical initialization required")
    complete = all(r["status"] == "complete" for i in indexes.values() for r in i["checkpoints"])
    passed = complete and not cohort_issues
    provenance = {"schema": "t2-supp-index-audit-v1", "origin": origin,
                  "matrix_sha256": T.sha(T.MATRIX), "index_driver_sha256": T.sha(Path(__file__)),
                  "training_sources": matrix["sources"], "expected_runs": len(jobs),
                  "initial_pairing": pairing, "issues": cohort_issues, "pass": passed,
                  "supplementary_freeze_sha256": T.sha(freeze) if freeze else None,
                  "gate_sha256": T.sha(gate) if gate else None}
    for index in indexes.values():
        index.update(complete_real_runs=sum(r["status"] == "complete" for r in index["checkpoints"]),
                     consistent_environment_source_bank_projection=len(identities) == 1,
                     paired_initialization=all(v["four_groups_identical_initial_weights"] for v in pairing.values()),
                     cohort_audit=provenance, pass_=passed)
        index["pass"] = index.pop("pass_")
    return indexes, provenance


def write_indexes(output, indexes, receipt):
    """Fresh directory only; interrupted writes cannot be mistaken for a completed audit."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    for stage, index in indexes.items():
        (output / f"{stage}_index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    (output / "audit.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--origin", choices=["new", "reused"], default="new")
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--gate", type=Path)
    args = parser.parse_args()
    indexes, receipt = audit(args.runs, origin=args.origin, freeze=args.freeze, gate=args.gate)
    write_indexes(args.output, indexes, receipt)
    print(json.dumps({"pass": receipt["pass"], "origin": args.origin, "expected": receipt["expected_runs"],
                      "complete": {s: i["complete_real_runs"] for s, i in indexes.items()},
                      "issues": receipt["issues"]}))
    raise SystemExit(0 if receipt["pass"] else 2)
