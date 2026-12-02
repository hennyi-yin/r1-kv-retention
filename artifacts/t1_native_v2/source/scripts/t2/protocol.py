"""Dependency-free, versioned contract shared with T1 and T3."""
import hashlib
import json
import math
import random
from pathlib import Path

VERSION = "t2-v1"
FEATURES = ["relative_position", "key_rms_over_10", "value_rms_over_10",
            "resident_over_1024", "capacity_over_1024", "delta_over_1024",
            "block_fraction", "block_id_over_128", "bias"]
HISTORY_COLUMNS = [5]  # Current capacity is always visible; only its change is ablated.
SPLIT_STARTS = {"train": 1000000, "validation": 2000000, "test": 3000000}
REGIMES = ["fixed", "episode_random", "shock"]
POLICY_SEEDS = [7917, 15511, 29009]
MODEL_REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def chunk_plan(length, schedule_id):
    """All schedules share boundaries, including drop endpoints (max append 64).

    Paired drops have EXACTLY floor(length/2) low-budget tokens, even with a
    partial final chunk. Full reference uses the same boundaries.
    """
    if length < 16:
        raise ValueError("Context must contain at least 16 tokens")
    half = length // 2
    starts = {"shock": length // 4, "early": length // 8, "late": 3 * length // 8}
    bounds = {0, length, *range(64, length, 64)}
    for start in starts.values():
        bounds.update([start, start + half])
    bounds = sorted(bounds)
    if schedule_id.startswith("fixed_"):
        low = high = int(schedule_id.split("_")[1])
        drop = None
    else:
        timing, severity = schedule_id.split("_")
        if timing not in starts or severity not in ["train", "ood"]:
            raise ValueError("Unknown schedule: " + schedule_id)
        low, high = (256, 512) if severity == "train" else (192, 576)
        drop = starts[timing]
    if low < 96:
        raise ValueError("Capacity incompatible with protected blocks")
    plan = []
    for begin, end in zip(bounds, bounds[1:]):
        cap = low if drop is not None and drop <= begin < drop + half else high
        plan.append({"start": begin, "end": end, "capacity": cap})
    return plan


def schedule_stats(plan):
    total = sum(row["end"] - row["start"] for row in plan)
    weighted = sum((r["end"] - r["start"]) * r["capacity"] for r in plan)
    return {"tokens": total, "weighted_budget": weighted,
            "mean_capacity": weighted / total,
            "minimum": min(r["capacity"] for r in plan),
            "maximum": max(r["capacity"] for r in plan)}


def training_schedules(regime, count, seed):
    if count % 2:
        raise ValueError("Even episode count needed for balanced randomized budgets")
    if regime == "fixed":
        return ["fixed_384"] * count
    if regime == "shock":
        return ["shock_train"] * count
    if regime == "episode_random":
        schedules = ["fixed_256", "fixed_512"] * (count // 2)
        random.Random(seed).shuffle(schedules)
        return schedules
    raise ValueError(regime)


def task_spec(split, index):
    if split not in SPLIT_STARTS or not 0 <= index < 100000:
        raise ValueError("Invalid split/index")
    return {"case_id": "synthetic-v2-{}-{:06d}".format(split, index),
            "task_version": "synthetic-v2", "split": split,
            "task_seed": SPLIT_STARTS[split] + index,
            "target_index": index % 32}


def matrix(stage, precision="bf16"):
    if stage not in ["m2", "main"]:
        raise ValueError(stage)
    seeds = POLICY_SEEDS[:1] if stage == "m2" else POLICY_SEEDS
    jobs = []
    for regime in REGIMES:
        for seed in seeds:
            config = {"schema_version": VERSION, "stage": stage,
                      "run_id": "{}-{}-s{}".format(stage, regime, seed),
                      "regime": regime, "policy_seed": seed, "action_seed": seed + 70000,
                      "schedule_seed": 93001, "task_seed_namespace": SPLIT_STARTS,
                      "episodes": 96 if stage == "m2" else 8192,
                      "batch_size": 8 if stage == "m2" else 32,
                      "learning_rate": 0.002, "entropy_coefficient": 0.01,
                      "grad_clip": 1.0, "baseline_decay": 0.9,
                      "validation_cases": 32 if stage == "m2" else 128,
                      "validation_every_updates": 4 if stage == "m2" else 32,
                      "validation_schedules": ["fixed_384", "shock_train"],
                      "history_features": True, "reward": "terminal_binary_em",
                      "scorer_version": "synthetic-extracted-code-v1",
                      "model_id": "Qwen/Qwen3-1.7B", "model_revision": MODEL_REVISION,
                      "precision": precision,
                      "features": FEATURES, "decode_max_tokens": 12,
                      "environment_contract": "pre-drop-post-append-v1"}
            jobs.append(config)
    return jobs


def validate_config(config):
    reference = matrix(config["stage"])[0]
    if set(config) != set(reference):
        raise ValueError("Unexpected/missing config fields")
    if config["schema_version"] != VERSION or config["features"] != FEATURES:
        raise ValueError("Incompatible schema/features")
    if config["regime"] not in REGIMES or config["reward"] != "terminal_binary_em":
        raise ValueError("Unsupported regime/reward")
    if config["scorer_version"] != "synthetic-extracted-code-v1":
        raise ValueError("Unsupported scorer")
    if config["environment_contract"] != "pre-drop-post-append-v1":
        raise ValueError("Unsupported environment")
    if config["model_revision"] != MODEL_REVISION:
        raise ValueError("Unexpected model revision")
    if config["precision"] not in ["bf16", "fp16"]:
        raise ValueError("Unsupported precision")
    count, batch = config["episodes"], config["batch_size"]
    if count < 2 or count % 2 or count % batch or batch < 1:
        raise ValueError("Incomplete or unbalanced update batches")
    if config["validation_cases"] < 1 or config["validation_every_updates"] < 1:
        raise ValueError("Invalid validation budget")
    if not all(math.isfinite(config[k]) for k in ["learning_rate", "grad_clip", "entropy_coefficient", "baseline_decay"]):
        raise ValueError("Nonfinite optimizer settings")
    if config["learning_rate"] <= 0 or config["grad_clip"] <= 0 or config["entropy_coefficient"] < 0 or not 0 <= config["baseline_decay"] < 1:
        raise ValueError("Invalid optimizer settings")
    if type(config["history_features"]) is not bool:
        raise ValueError("history_features must be a boolean")
    training_schedules(config["regime"], count, config["schedule_seed"])
    for schedule in config["validation_schedules"]:
        chunk_plan(704, schedule)
    return config
