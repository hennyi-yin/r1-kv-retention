"""Task P hand-off: decisions, job matrix and calibration helpers (no model or final data needed)."""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import t3_taskp  # noqa: E402
from t3.runtime import case_random_seed  # noqa: E402
from t3.schedules import TEST_SCHEDULES  # noqa: E402

DECISIONS = json.loads((ROOT / "artifacts" / "t3_taskp" / "decisions.json").read_text(encoding="utf-8"))


def test_decisions_match_the_v3_plan():
    assert DECISIONS["schedules"] == TEST_SCHEDULES and DECISIONS["precision"] == "bf16"
    assert DECISIONS["prompt_version"] == "synp-v3-qwen3-nonthinking-code-cue" and DECISIONS["markers"] == "default"
    assert DECISIONS["checkpoint_slots"]["rl"] == {"main": 9, "ablation": 3, "control": 3}
    assert DECISIONS["full_cache_gate"] == t3_taskp.FULL_CACHE_GATE


def test_job_matrix_layout():
    ids = ["synp-v3-53000", "synp-v3-53001"]
    jobs = t3_taskp.matrix_jobs(DECISIONS, ids)
    per_case = 1 + len(TEST_SCHEDULES) * (5 + 3 + 15)
    assert len(jobs) == per_case * len(ids)
    keys = {(j["case_id"], j["method_id"], j["schedule_id"], j["checkpoint"]) for j in jobs}
    assert len(keys) == len(jobs)  # the join key is unique
    by = Counter(j["method_id"] for j in jobs)
    assert by["full_cache"] == 2 and by["rl"] == 2 * 5 * 15 and by["untrained"] == 2 * 5 * 3
    for j in jobs:
        assert j["random_case_seed"] == (case_random_seed(j["case_id"]) if j["method_id"] == "random" else None)
        assert (j["checkpoint"] is not None) == (j["method_id"] in ("rl", "untrained"))


def test_pearson():
    assert t3_taskp.pearson([0, 1, 0, 1], [0, 1, 0, 1]) == 1
    assert t3_taskp.pearson([0, 1], [1, 1]) is None
