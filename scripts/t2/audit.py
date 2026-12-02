"""Checkpoint completeness audit; missing/diagnostic runs never count as real."""
import json
from pathlib import Path
from .protocol import digest, read_json, validate_config


def audit_matrix(config_dir, runs_dir, stage="main"):
    config_paths = sorted(Path(config_dir).glob(stage + "-*.json"))
    expected_count = 9 if stage == "main" else 3
    if len(config_paths) != expected_count:
        raise ValueError("Expected {} configurations".format(expected_count))
    rows = []
    environments = set()
    for path in config_paths:
        config = validate_config(read_json(path))
        folder = Path(runs_dir) / config["run_id"]
        row = {"run_id": config["run_id"], "directory": str(folder), "status": "missing", "issues": []}
        if folder.exists():
            required = ["config.json", "manifest.json", "integrity.json", "best.pt", "final.pt",
                        "episodes.jsonl", "learning.jsonl", "validation.jsonl"]
            row["issues"] = ["missing:" + name for name in required if not (folder / name).is_file()]
            if (folder / "failure.json").exists():
                row["issues"].append("failure_record_present")
            if not row["issues"]:
                manifest, integrity = [read_json(folder / name) for name in ["manifest.json", "integrity.json"]]
                if digest(read_json(folder / "config.json")) != digest(config) or manifest["config_sha256"] != digest(config):
                    row["issues"].append("config_mismatch")
                if manifest["status"] != "complete":
                    row["issues"].append("not_complete")
                real_backend = manifest["backend"]["backend"]
                environments.add(tuple(manifest["backend"].get(k) for k in ["backend", "gpu", "precision", "torch", "transformers", "model_revision"]))
                if real_backend not in ["qwen_cuda", "qwen_mps"]:
                    row["issues"].append("diagnostic_NOT_real_model")
                if not all(integrity.get(k) is True for k in ["pass", "finite_gradients",
                    "checkpoint_logits_identical", "backend_weights_unchanged", "backend_frozen_no_grads"]):
                    row["issues"].append("integrity_failed")
                episodes = [json.loads(line) for line in (folder / "episodes.jsonl").read_text().splitlines()]
                if len(episodes) != config["episodes"] or len({r["case_id"] for r in episodes}) != config["episodes"]:
                    row["issues"].append("episode_count_or_duplicates")
                if any(r["split"] != "train" for r in episodes):
                    row["issues"].append("training_split_contamination")
                from .trainer import load_checkpoint
                for name in ["best.pt", "final.pt"]:
                    try:
                        _, data = load_checkpoint(folder / name, expected_backend=real_backend if real_backend in ["qwen_cuda", "qwen_mps"] else "qwen_cuda")
                        if data["config_sha256"] != digest(config):
                            row["issues"].append(name + ":config_mismatch")
                        if name == "final.pt" and data["completed_updates"] != config["episodes"] // config["batch_size"]:
                            row["issues"].append("final_update_count")
                    except (ValueError, RuntimeError, KeyError) as error:
                        row["issues"].append(name + ":" + str(error))
            row["status"] = "complete" if not row["issues"] else "incomplete_or_invalid"
        rows.append(row)
    return {"stage": stage, "expected": expected_count,
            "complete_real_runs": sum(r["status"] == "complete" for r in rows), "runs": rows,
            "consistent_environment": len(environments) <= 1,
            "pass": all(r["status"] == "complete" for r in rows) and len(environments) <= 1}
