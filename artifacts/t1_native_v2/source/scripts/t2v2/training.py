"""T3-compatible REINFORCE with atomic per-update recovery checkpoints."""
import copy
import hashlib
import json
import math
import os
from pathlib import Path

import torch

from t2.backends import parameter_hash
from t2.policy import Retainer
from t2.protocol import digest
from .contract import VERSION, source_identity, stream, validate
from .runtime import run
from .tasks import score, synthetic, validate_pair


def write(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    os.replace(tmp, path)


def save(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix+".tmp")
    torch.save(data, tmp)
    os.replace(tmp, path)


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_policy(path, device="cpu", expected_backend=None):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data.get("schema_version") != VERSION:
        raise ValueError("Legacy checkpoints cannot be relabelled as prefix-only v2")
    config = validate(data["config"])
    if digest(config) != data["config_sha256"]:
        raise ValueError("Checkpoint config hash mismatch")
    if expected_backend and data["backend"] != expected_backend:
        raise ValueError("Checkpoint backend mismatch")
    if not isinstance(data.get("completed_updates"), int) or not 0 <= data["completed_updates"] <= config["episodes"]//config["batch_size"]:
        raise ValueError("Invalid checkpoint update count")
    policy = Retainer().to(device)
    policy.load_state_dict(data["policy"], strict=True)
    if any(not torch.isfinite(p).all() for p in policy.parameters()):
        raise ValueError("Nonfinite policy")
    return policy.eval(), data


def make_bank(tokenizer, config):
    cue=config["prompt_version"].endswith("-code-cue")
    train = [synthetic(tokenizer, "train", i, cue=cue) for i in range(config["train_pool_size"])]
    validation = [synthetic(tokenizer, "validation", i, cue=cue) for i in range(config["validation_cases"])]
    seen = set()
    for split in [train, validation]:
        for case, label in split:
            validate_pair(case, label)
            if label["context_hash"] in seen:
                raise ValueError("Duplicate prefix across train/validation cases")
            seen.add(label["context_hash"])
    identity = digest({"train": train, "validation": validation})
    return train, validation, identity


def evaluate(backend, policy, config, cases):
    rewards = []
    with torch.no_grad():
        for schedule in config["validation_schedules"]:
            for case, label in cases:
                row, _, _ = backend.run(case, schedule, "rl", policy,
                    history_features=config["history_features"])
                rewards.append(score(row["prediction_raw"], label["gold_aliases"], case["task_id"]))
    return sum(rewards)/len(rewards)


def train(config, backend, output, resume=False, max_updates=None):
    validate(config)
    output = Path(output)
    source = source_identity()
    backend_id = copy.deepcopy(backend.identity)
    if config["precision"] != backend_id["precision"]:
        raise ValueError("Backend precision differs from config")
    if any(p.requires_grad for p in backend.model.parameters()):
        raise ValueError("Language model must be frozen")
    bank, validation, bank_hash = make_bank(backend.tokenizer, config)
    model_hash = parameter_hash(backend.model)
    if output.exists() and not resume:
        raise FileExistsError("Use a new output, or explicit resume with matching provenance")
    output.mkdir(parents=True, exist_ok=True)
    updates_dir = output/"updates"
    updates_dir.mkdir(exist_ok=True)
    device = next(backend.model.parameters()).device
    with torch.random.fork_rng(devices=[] if device.type != "cuda" else [device]):
        torch.manual_seed(config["policy_seed"])
        policy = Retainer().to(device)
    policy.action_diagnostics = None  # Detailed v2 events are explicitly collected by the runtime.
    optimizer = torch.optim.Adam(policy.parameters(), lr=config["learning_rate"])
    generator = torch.Generator(device="cpu" if device.type == "mps" else device).manual_seed(config["action_seed"])
    total_updates = config["episodes"]//config["batch_size"]
    initial_path = output/"initial.pt"
    initial_score, best, best_update, ema, completed = None, -math.inf, None, .5, 0
    base = {"schema_version": VERSION, "config": config, "config_sha256": digest(config),
            "source": source, "backend": backend_id, "case_bank_sha256": bank_hash,
            "llm_sha256": model_hash}
    def checkpoint(update, **extra):
        return {**base, "policy": policy.state_dict(), "optimizer": optimizer.state_dict(),
                "action_rng_state": generator.get_state(), "torch_rng_state": torch.get_rng_state(),
                "completed_updates": update, "ema_baseline": ema, "best_validation": best,
                "best_update": best_update, "initial_validation": initial_score, **extra}
    if initial_path.exists():
        _, initial = load_policy(initial_path)
        for key in ["config_sha256", "source", "backend", "case_bank_sha256", "llm_sha256"]:
            if initial[key] != base[key]:
                raise ValueError("Resume provenance mismatch: "+key)
        initial_score = initial["initial_validation"]
        committed = sorted(updates_dir.glob("u*.pt"))
        for i, path in enumerate(committed, 1):
            if path.name != f"u{i:06d}.pt":
                raise ValueError("Non-contiguous committed updates")
        if committed:
            policy, state = load_policy(committed[-1], device, backend_id)
            policy.action_diagnostics = None
            for key in ["config_sha256", "source", "backend", "case_bank_sha256", "llm_sha256"]:
                if state[key] != base[key]:
                    raise ValueError("Resume state mismatch: "+key)
            completed = state["completed_updates"]
            if completed != len(committed):
                raise ValueError("Committed checkpoint/update mismatch")
            optimizer = torch.optim.Adam(policy.parameters(), lr=config["learning_rate"])
            optimizer.load_state_dict(state["optimizer"])
            for values in optimizer.state.values():
                for key, tensor in values.items():
                    if isinstance(tensor, torch.Tensor) and key != "step":
                        values[key] = tensor.to(device)
            generator.set_state(state["action_rng_state"].cpu())
            torch.set_rng_state(state["torch_rng_state"].cpu())
            best, best_update, ema = state["best_validation"], state["best_update"], state["ema_baseline"]
        else:
            policy.load_state_dict(initial["policy"])
    else:
        if list(output.iterdir()) != [updates_dir] and any(p.name != "updates" for p in output.iterdir()):
            raise ValueError("Partial setup without initial checkpoint; use a fresh output directory")
        initial_score = evaluate(backend, policy, config, validation)
        save(initial_path, checkpoint(0))
        write(output/"config.json", config)
        write(output/"case_bank.json", {"sha256": bank_hash, "train": bank, "validation": validation})
    initial_weights = torch.load(initial_path, map_location="cpu", weights_only=True)["policy"]
    write(output/"manifest.json", {**base, "status": "running", "completed_updates": completed})
    order = stream(config)
    last_update = min(total_updates, completed+max_updates) if max_updates is not None else total_updates
    try:
        for update in range(completed+1, last_update+1):
            policy.train()
            terms, entropy_terms, rewards, episode_rows = [], [], [], []
            for episode_index in range((update-1)*config["batch_size"], update*config["batch_size"]):
                case_index, schedule = order[episode_index]
                case, label = bank[case_index]
                row, logp, entropy = backend.run(case, schedule, "rl", policy,
                    train=True, generator=generator, history_features=config["history_features"])
                reward = score(row["prediction_raw"], label["gold_aliases"], case["task_id"])
                if logp is None or entropy is None:
                    raise RuntimeError("No policy actions in training episode")
                terms.append(-(reward-ema)*logp)
                entropy_terms.append(entropy)
                rewards.append(reward)
                episode_rows.append({**row, "reward": reward, "scorer_version": config["scorer_version"],
                    "episode_index": episode_index, "pool_index": case_index,
                    "epoch": episode_index//config["train_pool_size"], "update": update,
                    "training_setting": config["regime"], "policy_seed": config["policy_seed"],
                    "policy_id": config["run_id"], "case_manifest_id": bank_hash,
                    "run_config_id": digest(config), "format_failure": not bool(__import__("re").fullmatch(r"[0-9]{4}",row["prediction_raw"].strip()))})
            loss = torch.stack(terms).mean()-config["entropy_coefficient"]*torch.stack(entropy_terms).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if not torch.isfinite(loss) or any(p.grad is None or not torch.isfinite(p.grad).all() for p in policy.parameters()):
                raise RuntimeError("Nonfinite loss or gradient")
            gradient_norm = float(torch.nn.utils.clip_grad_norm_(policy.parameters(), config["grad_clip"]))
            optimizer.step()
            if not math.isfinite(gradient_norm) or any(not torch.isfinite(p).all() for p in policy.parameters()):
                raise RuntimeError("Nonfinite update")
            ema = config["baseline_decay"]*ema+(1-config["baseline_decay"])*sum(rewards)/len(rewards)
            value, selected = None, False
            if update % config["validation_every_updates"] == 0 or update == total_updates:
                policy.eval()
                value = evaluate(backend, policy, config, validation)
                selected = value > best
                if selected:
                    best, best_update = value, update
            state = checkpoint(update, episodes=episode_rows,
                learning={"update": update, "episodes": update*config["batch_size"],
                          "reward_mean": sum(rewards)/len(rewards), "loss": float(loss.detach()),
                          "entropy": float(torch.stack(entropy_terms).mean().detach()),
                          "grad_norm_preclip": gradient_norm},
                validation={"update": update, "score": value, "selected": selected} if value is not None else None)
            # Atomic update files commit weights, optimizer/RNG and exact batch logs together.
            # An interrupted uncommitted batch is replayed; it never creates duplicate final rows.
            save(updates_dir/f"u{update:06d}.pt", state)
            completed = update
            print(json.dumps({"run_id": config["run_id"], "update": update,
                              "reward": sum(rewards)/len(rewards), "validation": value}), flush=True)
        if completed != total_updates:
            write(output/"manifest.json", {**base, "status": "paused_at_update_boundary", "completed_updates": completed})
            return {"complete": False, "completed_updates": completed}
        all_episodes, learning, validations = [], [], [{"update": 0, "score": initial_score, "selected": False}]
        for path in sorted(updates_dir.glob("u*.pt")):
            state = torch.load(path, map_location="cpu", weights_only=True)
            all_episodes.extend(state["episodes"]); learning.append(state["learning"])
            if state["validation"] is not None: validations.append(state["validation"])
        for name, rows in [("episodes", all_episodes), ("learning", learning), ("validation", validations)]:
            temp = output/(name+".jsonl.tmp")
            temp.write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in rows), encoding="utf-8")
            os.replace(temp, output/(name+".jsonl"))
        save(output/"final.pt", checkpoint(completed))
        best_state = torch.load(updates_dir/f"u{best_update:06d}.pt", map_location="cpu", weights_only=True)
        for key in ["episodes", "learning", "validation"]: best_state.pop(key, None)
        save(output/"best.pt", best_state)
        loaded, _ = load_policy(output/"final.pt", device, backend_id)
        probe = torch.linspace(-1, 1, 63, device=device).reshape(7, 9)
        delta = sum(float((value.detach().cpu()-initial_weights[k]).square().sum()) for k,value in policy.state_dict().items())**.5
        integrity = {"finite_gradients": all(math.isfinite(r["grad_norm_preclip"]) for r in learning),
            "controller_delta_l2": delta, "checkpoint_logits_identical": torch.equal(policy(probe),loaded(probe)),
            "backend_weights_unchanged": parameter_hash(backend.model)==model_hash,
            "backend_frozen_no_grads": all(not p.requires_grad and p.grad is None for p in backend.model.parameters()),
            "query_policy_calls": sum(r["query_policy_calls"] for r in all_episodes),
            "query_evictions": sum(r["query_evictions"] for r in all_episodes),
            "positive_reward_count": sum(r["reward"] for r in all_episodes),
            "format_failures": sum(r["format_failure"] for r in all_episodes),
            "train_episodes": len(all_episodes), "unique_train_cases": len({r["case_id"] for r in all_episodes}),
            "initial_validation": initial_score, "best_validation": best, "best_update": best_update}
        integrity["pass"] = bool(integrity["finite_gradients"] and delta>0 and integrity["checkpoint_logits_identical"] and
            integrity["backend_weights_unchanged"] and integrity["backend_frozen_no_grads"] and
            integrity["query_policy_calls"] == integrity["query_evictions"] == 0 and len(all_episodes)==config["episodes"])
        if source_identity() != source:
            raise RuntimeError("Source changed during training")
        write(output/"integrity.json", integrity)
        write(output/"manifest.json", {**base, "status": "complete" if integrity["pass"] else "failed_integrity", "completed_updates": completed})
        if not integrity["pass"]:
            raise RuntimeError("Integrity failed")
        return integrity
    except Exception as error:
        write(output/"failure.json", {"type": type(error).__name__, "reason": str(error), "committed_updates": completed})
        raise
