"""Versioned candidate protocol, independent of CUDA and of legacy checkpoints."""
import math
import random
from pathlib import Path

from t2.protocol import FEATURES, MODEL_REVISION, POLICY_SEEDS, REGIMES, digest

VERSION = "t2-t3-prefix-v2"
SCORER = "strict-ascii-code-v2"
SCHEDULES = ["fixed_256", "fixed_448", "fixed_512", "early_drop", "late_drop"]
SPLIT_START = {"train": 51000, "validation": 52000, "final": 53000}
PROMPT = "qwen3-nonthinking-prefix-v2"


def plan(length, schedule):
    """Shared boundaries and exactly length//4 low tokens in paired schedules.

    At 1024 tokens, early occupies chunks 6..9 and late 10..13, as T3 proposes.
    The ID training shock occupies chunks 8..11; final timing pair is held out.
    """
    if length < 128:
        raise ValueError("Prefix too short for the shared schedule")
    starts = {"early_drop": 3*length//8, "id_shock": length//2,
              "late_drop": 5*length//8}
    duration = length//4
    boundaries = {0, length, *range(64, length, 64)}
    for start in starts.values():
        boundaries.update([start, start+duration])
    boundaries = sorted(boundaries)
    if schedule.startswith("fixed_"):
        low = high = int(schedule.removeprefix("fixed_"))
        start = None
    elif schedule in starts:
        low, high, start = 256, 512, starts[schedule]
    else:
        raise ValueError("Unknown v2 schedule")
    if low < 96:
        raise ValueError("Capacity cannot accommodate protected blocks")
    return [{"start": a, "end": b, "capacity": low if start is not None and start <= a < start+duration else high}
            for a, b in zip(boundaries, boundaries[1:])]


def budgets(rows):
    tokens = sum(r["end"]-r["start"] for r in rows)
    weighted = sum((r["end"]-r["start"])*r["capacity"] for r in rows)
    return {"tokens": tokens, "weighted_budget": weighted, "mean_capacity": weighted/tokens,
            "minimum": min(r["capacity"] for r in rows), "maximum": max(r["capacity"] for r in rows)}


def matrix(stage="main", precision="fp16", code_cue=True):
    if stage not in ["pilot", "main"]:
        raise ValueError("stage must be pilot or main")
    return [{"schema_version": VERSION, "stage": stage,
             "run_id": f"v2-{stage}-{regime}-s{seed}", "regime": regime,
             "policy_seed": seed, "action_seed": seed+70000,
             "data_seed": 93002, "schedule_seed": 93001,
             "episodes": 16 if stage == "pilot" else 8192,
             "batch_size": 8 if stage == "pilot" else 32,
             "train_pool_size": 256, "validation_cases": 6 if stage == "pilot" else 24,
             "validation_every_updates": 2 if stage == "pilot" else 32,
             "learning_rate": .002, "entropy_coefficient": .01,
             "grad_clip": 1., "baseline_decay": .9, "history_features": True,
             "precision": precision, "features": FEATURES, "model_revision": MODEL_REVISION,
             "environment_contract": "prefix-freeze-no-query-eviction-v2",
             "scorer_version": SCORER, "prompt_version": PROMPT+("-code-cue" if code_cue else ""),
             "prefix_tokens": 1024, "decode_max_tokens": 12,
             "validation_schedules": ["fixed_448", "id_shock"]}
            for regime in REGIMES for seed in (POLICY_SEEDS if stage == "main" else POLICY_SEEDS[:1])]


def validate(config):
    if set(config) != set(matrix(config.get("stage"))[0]):
        raise ValueError("Unexpected config fields")
    for key, value in {"schema_version": VERSION, "features": FEATURES,
                       "model_revision": MODEL_REVISION, "environment_contract": "prefix-freeze-no-query-eviction-v2",
                       "scorer_version": SCORER,
                       "prefix_tokens": 1024, "decode_max_tokens": 12}.items():
        if config[key] != value:
            raise ValueError("Incompatible protocol: "+key)
    if config["prompt_version"] not in [PROMPT,PROMPT+"-code-cue"]:
        raise ValueError("Unsupported prompt version")
    if config["regime"] not in REGIMES or config["precision"] not in ["fp16", "bf16"]:
        raise ValueError("Unsupported regime or precision")
    for key in ["episodes", "batch_size", "train_pool_size", "validation_cases", "validation_every_updates"]:
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError("Positive integer required: "+key)
    if config["train_pool_size"] > 1000 or config["validation_cases"] > 1000:
        raise ValueError("Split seed range exhausted")
    if config["episodes"] % config["batch_size"] or config["episodes"] % 4:
        raise ValueError("Complete batches and capacity-balanced episodes required")
    if type(config["history_features"]) is not bool:
        raise ValueError("Boolean history_features required")
    for key in ["learning_rate", "entropy_coefficient", "grad_clip", "baseline_decay"]:
        if not math.isfinite(config[key]):
            raise ValueError("Nonfinite hyperparameter")
    if config["learning_rate"] <= 0 or config["grad_clip"] <= 0 or config["entropy_coefficient"] < 0 or not 0 <= config["baseline_decay"] < 1:
        raise ValueError("Invalid optimizer settings")
    if config["validation_schedules"] != ["fixed_448", "id_shock"]:
        raise ValueError("Checkpoint selection must exclude held-out timing schedules")
    for key in ["policy_seed", "action_seed", "data_seed", "schedule_seed"]:
        if type(config[key]) is not int or config[key] < 0:
            raise ValueError("Invalid seed")
    if Path(config["run_id"]).name != config["run_id"] or config["run_id"] in [".", "..", ""]:
        raise ValueError("Invalid run ID")
    return config


def stream(config):
    """Independent context pool; deterministic reshuffle each epoch, shared across regimes/seeds."""
    order, epoch = [], 0
    while len(order) < config["episodes"]:
        indices = list(range(config["train_pool_size"]))
        random.Random(config["data_seed"]+epoch).shuffle(indices)
        order.extend(indices)
        epoch += 1
    count = config["episodes"]
    if config["regime"] == "fixed":
        schedules = ["fixed_448"]*count
    elif config["regime"] == "shock":
        schedules = ["id_shock"]*count
    else:
        # 1/4 at 256 and 3/4 at 512 => mean 448, matching the quarter-length shock.
        schedules = ["fixed_256"]*(count//4)+["fixed_512"]*(3*count//4)
        random.Random(config["schedule_seed"]).shuffle(schedules)
    return list(zip(order[:count], schedules))


def source_identity():
    import hashlib
    root = Path(__file__).resolve().parents[2]
    paths = sorted((root/"scripts/t2v2").glob("*.py")) + sorted((root/"scripts/t2").glob("*.py")) + [root/"scripts/t2v2_run.py",
        root/"scripts/r1_common.py",
        root/"scripts/r1_feasibility.py"]
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths if p.exists()}
