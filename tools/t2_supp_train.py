"""Separate new-seed entry; unchanged original CUDA trainer and ID checkpoint rule.

bind-gate verifies a matching gate and creates a supplementary-only freeze.
train refuses stale matrix/spec/wrapper/gate/data BEFORE loading the model.
The historical 15-job freeze is never edited or used as permission for new jobs.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from t2.protocol import digest
from t2v3.contract import matrix as original_matrix, source_identity, validate
from t2v3.data import data_provenance
from t3.common import load_json, obj_hash
from t2_supp_design import ORIGINAL_SEEDS, NEW_SEEDS, GROUPS
import t3_supp as T3

ART = ROOT / "artifacts/t2_supp_20261210"
MATRIX = ART / "training_matrix.json"
BOUND = [MATRIX, ART / "analysis_spec.json", ROOT / "artifacts/t3_supp/spec.json",
         ROOT / "tools/t2_supp_train.py", ROOT / "tools/t2_supp_design.py", ROOT / "tools/t2_supp_stats.py"]


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def verify_matrix(path=MATRIX):
    m = load_json(path)
    if m.get("schema") != "t2-supp-training-matrix-v1" or m.get("sources") != source_identity():
        raise ValueError("Stale/invalid supplementary matrix")
    spec = T3.active_spec()
    analysis = load_json(ART / "analysis_spec.json")
    if (m["rules_hash"] != T3.rules_hash(spec) or spec["data"]["final"]["cases"] != 192
            or analysis["cases"] != 192 or analysis["alpha"] != .05
            or analysis["training_matrix_sha256"] != sha(path)
            or analysis["statistics_driver_sha256"] != sha(ROOT / "tools/t2_supp_stats.py")):
        raise ValueError("Stale trajectory, case count, matrix or analysis binding")
    parent = ROOT / m["parent_training_freeze"]
    if sha(parent) != m["parent_freeze_sha256"] or load_json(parent)["source"] != m["sources"]:
        raise ValueError("Parent freeze changed")
    if m["original_seeds"] != ORIGINAL_SEEDS or m["new_seeds"] != NEW_SEEDS or m["groups"] != GROUPS:
        raise ValueError("Seed/group scope changed")
    if len(m["jobs"]) != 32 or {(j["group"], j["seed"]) for j in m["jobs"]} != {(g, s) for g in GROUPS for s in ORIGINAL_SEEDS + NEW_SEEDS}:
        raise ValueError("Incomplete/duplicate seed matrix")
    if [m.get(k) for k in ["expected_checkpoints", "reused", "new_runs"]] != [32, 12, 20]:
        raise ValueError("Declared matrix totals changed")
    for j in m["jobs"]:
        c = validate(j["config"])
        stage = "ablation" if j["group"] == "projection_masked" else "main"
        regime = "shock" if j["group"] == "projection_masked" else j["group"]
        reference = next(x for x in original_matrix(stage) if x["regime"] == regime)
        reference.update(policy_seed=j["seed"], action_seed=j["seed"] + 70000,
                         run_id=f"v3-{stage}-{regime}-s{j['seed']}")
        if (c != reference or j["run_id"] != c["run_id"] or j["stage"] != stage
                or digest(c) != j["config_sha256"] or data_provenance(c) != j["data_artifacts"]):
            raise ValueError("Method/config/data changed")
        if j["seed"] in NEW_SEEDS:
            if j["origin"] != "new_training" or load_json(ROOT / j["config_path"]) != c:
                raise ValueError("New config differs")
        else:
            if j["origin"] != "reuse_original" or sha(ROOT / j["reused_index"]) != j["reused_index_sha256"]:
                raise ValueError("Reused index changed")
            index = load_json(ROOT / j["reused_index"])
            hits = [x for x in index["checkpoints"] if x["run_id"] == c["run_id"]]
            if not index["pass"] or len(hits) != 1 or hits[0] != j["reused_checkpoint"]:
                raise ValueError("Reused checkpoint metadata differs from its audited index")
    return m


def binding(): return {p.relative_to(ROOT).as_posix(): sha(p) for p in BOUND}


def bind(gate_path, output):
    m = verify_matrix(); gate = load_json(gate_path); p = gate.get("provenance", {})
    original = load_json(ROOT / m["parent_training_freeze"])["pilot_index"]["checkpoints"][0]["backend"]
    if (not gate.get("pass") or not gate.get("target_precision_numerics_pass")
            or p.get("precision") != "bf16" or p.get("source_hashes") != m["sources"]
            or p.get("model_assets") != original["verified_model_assets"]):
        raise ValueError("Matching original-method BF16 gate required")
    for key in ["gpu", "torch", "transformers"]:
        if p.get(key) != original[key]: raise ValueError("New/reused training environment would differ: " + key)
    if output.exists(): raise FileExistsError("Never overwrite a supplementary freeze")
    output.parent.mkdir(parents=True, exist_ok=True)
    result = {"schema": "t2-supp-training-freeze-v1", "scope": "20 new-seed training jobs only, no final execution authorization",
              "gate_sha256": sha(gate_path), "matrix_sha256": sha(MATRIX), "bindings": binding(),
              "jobs": [{"run_id": j["run_id"], "config_sha256": j["config_sha256"]} for j in m["jobs"] if j["origin"] == "new_training"],
              "note": "A bind checks the recorded gate. Actual CUDA/device/numerics are rechecked by real_backend before training."}
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def checked_job(freeze_path, gate_path, config_path):
    m = verify_matrix(); fr = load_json(freeze_path)
    if (fr.get("schema") != "t2-supp-training-freeze-v1" or fr.get("bindings") != binding()
            or fr.get("gate_sha256") != sha(gate_path) or fr.get("matrix_sha256") != sha(MATRIX)):
        raise ValueError("Stale supplementary freeze/gate/spec/wrapper")
    c = load_json(config_path)
    hits = [j for j in m["jobs"] if j["origin"] == "new_training" and j["config"] == c]
    if len(hits) != 1 or {"run_id": c["run_id"], "config_sha256": digest(c)} not in fr["jobs"]:
        raise ValueError("Job is not one of the 20 frozen new configurations")
    return c


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__); sub = p.add_subparsers(dest="command", required=True)
    b = sub.add_parser("bind-gate"); b.add_argument("--gate", type=Path, required=True); b.add_argument("--output", type=Path, required=True)
    t = sub.add_parser("train")
    for arg in ["freeze", "gate", "config", "model-dir", "output"]: t.add_argument("--" + arg, type=Path, required=True)
    t.add_argument("--resume", action="store_true"); t.add_argument("--max-updates", type=int)
    a = p.parse_args()
    if a.command == "bind-gate": print(json.dumps(bind(a.gate, a.output), indent=2))
    else:
        c = checked_job(a.freeze, a.gate, a.config)
        from t2v3_run import real_backend
        from t2v3.training import train
        backend = real_backend(str(a.gate), str(a.model_dir), "bf16")
        result = train(c, backend, a.output, resume=a.resume, max_updates=a.max_updates)
        print(json.dumps(result, indent=2))
