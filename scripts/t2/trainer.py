"""Batch REINFORCE. No final-test access from the training entry point."""
import json
import math
import platform
import subprocess
import time
from pathlib import Path
import torch
from .policy import Retainer
from .protocol import (VERSION, FEATURES, digest, task_spec, training_schedules,
                       validate_config, write_json)
from .backends import parameter_hash


def append(path, row):
    with Path(path).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def source_manifest():
    root = Path(__file__).resolve().parents[2]
    paths = sorted((root / "scripts/t2").glob("*.py")) + [root / "scripts/r1_feasibility.py", root / "scripts/t2_run.py", root / "scripts/r1_common.py"]
    files = {str(p.relative_to(root)): __import__("hashlib").sha256(p.read_bytes()).hexdigest() for p in paths}
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True)
    exported_commit = root / "SOURCE_COMMIT.txt"
    commit = git.stdout.strip() if git.returncode == 0 else (exported_commit.read_text().strip() if exported_commit.exists() else None)
    return {"git_head": commit, "source_sha256": files}


def save_checkpoint(path, policy, optimizer, config, backend, update, score, ema, generator, source):
    torch.save({"schema_version": VERSION, "features": FEATURES,
                "config": config, "config_sha256": digest(config),
                "policy": policy.state_dict(), "optimizer": optimizer.state_dict(),
                "backend_identity": json.loads(json.dumps(backend.identity)), "source": source,
                "completed_updates": update, "validation_score": score,
                "ema_baseline": ema, "torch_rng_state": torch.get_rng_state(),
                "action_rng_state": generator.get_state()}, path)


def load_checkpoint(path, device="cpu", expected_backend=None):
    data = torch.load(path, map_location=device, weights_only=True)
    if data["schema_version"] != VERSION or data["features"] != FEATURES:
        raise ValueError("Checkpoint interface mismatch")
    validate_config(data["config"])
    if digest(data["config"]) != data["config_sha256"]:
        raise ValueError("Checkpoint config hash mismatch")
    if expected_backend and data["backend_identity"]["backend"] != expected_backend:
        raise ValueError("Cannot evaluate diagnostic checkpoints as real LLM policies")
    policy = Retainer().to(device)
    policy.load_state_dict(data["policy"], strict=True)
    if any(not torch.isfinite(p).all() for p in policy.parameters()):
        raise ValueError("Nonfinite checkpoint weights")
    policy.eval()
    return policy, data


def evaluate(policy, backend, config, count, split="validation"):
    scores = []
    with torch.no_grad():
        for schedule in config["validation_schedules"]:
            for i in range(count):
                policy.action_diagnostics = []
                reward, _, _, _ = backend.run(task_spec(split, i), schedule, policy,
                                             False, None, config["history_features"])
                scores.append(reward)
    return sum(scores) / len(scores)


def train(config, backend, output):
    validate_config(config)
    if backend.name.startswith("qwen_") and config["precision"] != backend.identity["precision"]:
        raise ValueError("Config precision differs from the checked model backend")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    config_hash = digest(config)
    source = source_manifest()
    write_json(output / "config.json", config)
    write_json(output / "manifest.json", {"status": "running", "config_sha256": config_hash,
               "backend": backend.identity, "source": source,
               "python": platform.python_version(), "torch": str(torch.__version__)})
    torch.manual_seed(config["policy_seed"])
    policy = Retainer().to(backend.device)
    initial = {k: v.detach().clone() for k, v in policy.state_dict().items()}
    frozen_hash = parameter_hash(backend.model)
    if any(p.requires_grad for p in backend.model.parameters()):
        raise RuntimeError("Backend model is not frozen")
    optimizer = torch.optim.Adam(policy.parameters(), lr=config["learning_rate"])
    generator = torch.Generator(device="cpu" if backend.device == "mps" else backend.device).manual_seed(config["action_seed"])
    schedules = training_schedules(config["regime"], config["episodes"], config["schedule_seed"])
    batch = config["batch_size"]
    ema, best, best_update = 0.5, -math.inf, None
    rewards_all, norms, weighted_budgets, total_tokens = [], [], [], []
    started = time.perf_counter()
    try:
        initial_score = evaluate(policy, backend, config, config["validation_cases"])
        append(output / "validation.jsonl", {"update": 0, "score": initial_score, "selected": False})
        for update in range(1, config["episodes"] // batch + 1):
            terms, entropies, rewards = [], [], []
            for j in range(batch):
                i = (update - 1) * batch + j
                task, schedule = task_spec("train", i), schedules[i]
                policy.action_diagnostics = []
                reward, record, logp, entropy = backend.run(task, schedule, policy, True,
                                                           generator, config["history_features"])
                if not math.isfinite(reward) or logp is None or entropy is None:
                    raise RuntimeError("Nonfinite reward or no eviction actions")
                terms.append(-(reward - ema) * logp)
                entropies.append(entropy)
                rewards.append(reward)
                stats = record["schedule_stats"]
                action_events = policy.action_diagnostics
                position_bins = [0] * 4
                for event in action_events:
                    position_bins[min(3, int(event["relative_position"] * 4))] += 1
                record["action_diagnostics"] = {
                    "evicted_relative_position_quartile_counts": position_bins,
                    "candidate_count_mean": sum(e["candidates"] for e in action_events) / max(1, len(action_events)),
                    "feature_abs_max": max((e["feature_abs_max"] for e in action_events), default=0)}
                weighted_budgets.append(stats["weighted_budget"]); total_tokens.append(stats["tokens"])
                append(output / "episodes.jsonl", {**record, **task, "policy_id": config["run_id"],
                       "policy_seed": config["policy_seed"], "schedule_id": schedule,
                       "update": update, "episode_index": i,
                       "action_entropy": float(entropy.detach()), "baseline": ema})
            loss = torch.stack(terms).mean() - config["entropy_coefficient"] * torch.stack(entropies).mean()
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if any(p.grad is None or not torch.isfinite(p.grad).all() for p in policy.parameters()):
                raise RuntimeError("Missing/nonfinite gradients")
            grad_norm = float(torch.nn.utils.clip_grad_norm_(policy.parameters(), config["grad_clip"]))
            if not math.isfinite(grad_norm):
                raise RuntimeError("Nonfinite gradient norm")
            optimizer.step()
            if any(not torch.isfinite(p).all() for p in policy.parameters()):
                raise RuntimeError("Nonfinite updated parameters")
            norms.append(grad_norm); rewards_all.extend(rewards)
            # Baseline updated AFTER the batch: it never uses its own sampled return.
            ema = config["baseline_decay"] * ema + (1 - config["baseline_decay"]) * sum(rewards) / batch
            append(output / "learning.jsonl", {"update": update, "episodes": update * batch,
                   "loss": float(loss.detach()), "reward_mean": sum(rewards) / batch,
                   "entropy": float(torch.stack(entropies).mean().detach()),
                   "grad_norm_preclip": grad_norm, "baseline_after_update": ema})
            if update % config["validation_every_updates"] == 0 or update * batch == config["episodes"]:
                score = evaluate(policy, backend, config, config["validation_cases"])
                selected = score > best  # Earliest checkpoint wins exact ties.
                if selected:
                    best, best_update = score, update
                    save_checkpoint(output / "best.pt", policy, optimizer, config, backend,
                                    update, score, ema, generator, source)
                append(output / "validation.jsonl", {"update": update, "score": score, "selected": selected})
                print(json.dumps({"run_id": config["run_id"], "update": update,
                      "validation_score": score, "selected": selected,
                      "seconds_elapsed": time.perf_counter() - started}), flush=True)
        save_checkpoint(output / "final.pt", policy, optimizer, config, backend,
                        update, score, ema, generator, source)
        loaded, _ = load_checkpoint(output / "final.pt", backend.device, backend.name)
        probe = torch.linspace(-1, 1, 63, device=backend.device).reshape(7, 9)
        reload_equal = torch.equal(policy(probe), loaded(probe))
        delta = sum(float((v - initial[k]).square().sum()) for k, v in policy.state_dict().items()) ** 0.5
        model_unchanged = parameter_hash(backend.model) == frozen_hash
        no_grad = all(p.grad is None and not p.requires_grad for p in backend.model.parameters())
        integrity = {"finite_gradients": all(math.isfinite(n) for n in norms),
                     "controller_delta_l2": delta, "checkpoint_logits_identical": reload_equal,
                     "backend_weights_sha256_before": frozen_hash,
                     "backend_weights_unchanged": model_unchanged, "backend_frozen_no_grads": no_grad,
                     "positive_reward_count": sum(r > 0 for r in rewards_all),
                     "reward_rate": sum(rewards_all) / len(rewards_all),
                     "initial_validation": initial_score, "best_validation": best,
                     "best_update": best_update,
                     "realized_token_weighted_capacity": sum(weighted_budgets) / sum(total_tokens),
                     "seconds": time.perf_counter() - started,
                     "backend": backend.name,
                     "pass": bool(delta > 0 and reload_equal and model_unchanged and no_grad)}
        write_json(output / "integrity.json", integrity)
        if not integrity["pass"]:
            raise RuntimeError("Training integrity gate failed")
        write_json(output / "manifest.json", {"status": "complete", "config_sha256": config_hash,
                   "backend": backend.identity, "source": source, "integrity": integrity,
                   "python": platform.python_version(), "torch": str(torch.__version__)})
        return integrity
    except Exception as error:
        write_json(output / "failure.json", {"status": "failed", "exception": type(error).__name__, "reason": str(error)})
        raise
