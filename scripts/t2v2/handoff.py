"""Nine-job handoff index; no missing, legacy or diagnostic runs count as complete."""
import json
import pickle
from pathlib import Path

from t2.protocol import POLICY_SEEDS, REGIMES, digest
from .contract import VERSION, validate
from .training import file_hash, load_policy


def audit(config_dir, runs_dir, stage="main"):
    expected = 9 if stage == "main" else 3
    paths = sorted(Path(config_dir).glob(f"v2-{stage}-*.json"))
    if len(paths) != expected:
        raise ValueError("Expected exactly "+str(expected)+" v2 configs")
    rows, keys, environments = [], set(), set()
    shared = None
    for path in paths:
        config = validate(json.loads(path.read_text(encoding="utf-8")))
        key = (config["regime"], config["policy_seed"])
        if key in keys or config["stage"] != stage:
            raise ValueError("Duplicate/mismatched training matrix")
        keys.add(key)
        comparable = {k:v for k,v in config.items() if k not in ["run_id", "regime", "policy_seed", "action_seed"]}
        if shared is not None and comparable != shared:
            raise ValueError("Unmatched training budgets or hyperparameters")
        shared = comparable
        directory = Path(runs_dir)/config["run_id"]
        row = {"checkpoint_id": config["run_id"]+"-best", "training_setting": config["regime"],
               "policy_seed": config["policy_seed"], "run_id": config["run_id"],
               "config_sha256": digest(config), "status": "missing", "issues": []}
        required = ["best.pt", "final.pt", "initial.pt", "integrity.json", "manifest.json", "config.json",
                    "episodes.jsonl", "learning.jsonl", "validation.jsonl", "case_bank.json"]
        if directory.exists():
            row["issues"] = ["missing:"+name for name in required if not (directory/name).is_file()]
            if not row["issues"]:
                try:
                    manifest = json.loads((directory/"manifest.json").read_text(encoding="utf-8"))
                    integrity = json.loads((directory/"integrity.json").read_text(encoding="utf-8"))
                    backend = manifest["backend"]
                    if backend["backend"] not in ["qwen_cuda", "qwen_mps"]:
                        row["issues"].append("diagnostic_NOT_real_model")
                    if manifest["status"] != "complete" or manifest["config_sha256"] != digest(config):
                        row["issues"].append("incomplete_or_config_mismatch")
                    if json.loads((directory/"config.json").read_text(encoding="utf-8")) != config:
                        row["issues"].append("saved_config_mismatch")
                    required_checks = ["pass", "finite_gradients", "checkpoint_logits_identical",
                                       "backend_weights_unchanged", "backend_frozen_no_grads"]
                    if not all(integrity.get(k) is True for k in required_checks) or integrity.get("query_policy_calls") != 0 or integrity.get("query_evictions") != 0:
                        row["issues"].append("integrity_failed")
                    episodes = [json.loads(s) for s in (directory/"episodes.jsonl").read_text(encoding="utf-8").splitlines()]
                    if len(episodes) != config["episodes"] or [r["episode_index"] for r in episodes] != list(range(config["episodes"])):
                        row["issues"].append("missing_or_duplicate_episode_indices")
                    if any(r["split"] != "train" for r in episodes):
                        row["issues"].append("split_contamination")
                    validations = [json.loads(s) for s in (directory/"validation.jsonl").read_text(encoding="utf-8").splitlines()]
                    expected_updates = [0]+[u for u in range(1,config["episodes"]//config["batch_size"]+1)
                        if u%config["validation_every_updates"]==0 or u==config["episodes"]//config["batch_size"]]
                    if [v["update"] for v in validations] != expected_updates:
                        row["issues"].append("validation_count")
                    trained_validations = validations[1:]
                    best = max(trained_validations, key=lambda v:v["score"])
                    for name in ["initial.pt", "best.pt", "final.pt"]:
                        _, data = load_policy(directory/name, expected_backend=backend)
                        if data["config_sha256"] != digest(config) or data["source"] != manifest["source"] or data["case_bank_sha256"] != manifest["case_bank_sha256"]:
                            row["issues"].append(name+":provenance_mismatch")
                        if name=="best.pt" and (data["completed_updates"] != best["update"] or data["best_validation"] != best["score"]):
                            row["issues"].append("best_selection_not_validation_only")
                        if name=="final.pt" and data["completed_updates"] != config["episodes"]//config["batch_size"]:
                            row["issues"].append("final_update_count")
                    env = {k:backend.get(k) for k in ["backend", "gpu", "precision", "torch", "transformers", "model_revision", "environment_contract"]}
                    environments.add(digest({"environment":env,"source":manifest["source"],"bank":manifest["case_bank_sha256"]}))
                    row.update(checkpoint_path=str((directory/"best.pt").resolve()), checkpoint_sha256=file_hash(directory/"best.pt"),
                               selection_split="validation", selection_update=best["update"],
                               scorer_version=config["scorer_version"], prompt_version=config["prompt_version"],
                               environment_contract=config["environment_contract"], backend=backend,
                               unique_train_cases=len({e["case_id"] for e in episodes}))
                except (ValueError, RuntimeError, KeyError, OSError, EOFError, pickle.UnpicklingError) as error:
                    row["issues"].append(type(error).__name__+":"+str(error))
            row["status"] = "complete" if not row["issues"] else "incomplete_or_invalid"
        rows.append(row)
    expected_keys = {(r,s) for r in REGIMES for s in (POLICY_SEEDS if stage=="main" else POLICY_SEEDS[:1])}
    if keys != expected_keys:
        raise ValueError("Training setting/seed coverage mismatch")
    return {"schema_version": VERSION, "stage": stage, "expected": expected,
            "complete_real_runs": sum(r["status"]=="complete" for r in rows),
            "consistent_environment_source_and_bank": len(environments)<=1,
            "pass": all(r["status"]=="complete" for r in rows) and len(environments)<=1,
            "checkpoints": rows}
