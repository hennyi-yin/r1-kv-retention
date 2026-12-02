import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from t3.analysis import completeness, seed_average, seed_variation  # noqa: E402
from t3.freeze import matrix_jobs  # noqa: E402
from t3.runtime import case_random_seed  # noqa: E402

DECISIONS = {"schedules": ["early_drop", "late_drop"], "constrained_methods": ["sink_recent", "random", "rl"],
             "rl_checkpoints_per_setting": 1, "training_settings": ["fixed", "shock"]}


def rl_row(case, setting, ck, schedule, em):
    return {"case_id": case, "prompt_version": "syn-x", "task_id": "synthetic_code", "method_id": "rl",
            "training_setting": setting, "checkpoint_id": ck, "schedule_id": schedule, "exact_match": em,
            "pilot_rule_match": em, "format_ok": True, "stop_reason": "stop_token", "evidence_retained": True,
            "resident_tokens_at_query": 384, "position_stratum": "early"}


def test_matrix_jobs_layout_and_seeds():
    jobs = matrix_jobs(DECISIONS, [("synthetic", "syn-x", ["c1", "c2"]), ("qa_closed_book", "qa-closedbook-x", ["q1"])])
    # per context case: full cache + 2 schedules x (sink, random, 2 RL slots); closed book: 1
    assert len(jobs) == 2 * (1 + 2 * 4) + 1
    rl_slots = {j["checkpoint"] for j in jobs if j["method_id"] == "rl"}
    assert rl_slots == {"<T2 checkpoint index entry 1/2>", "<T2 checkpoint index entry 2/2>"}
    for j in jobs:
        if j["method_id"] == "random":
            assert j["random_case_seed"] == case_random_seed(j["case_id"])
        else:
            assert j["random_case_seed"] is None


def test_seed_average_keeps_settings_separate_and_averages_seeds():
    rows = [rl_row("c1", "fixed", "fixed_s1", "early_drop", 1), rl_row("c1", "fixed", "fixed_s2", "early_drop", 0),
            rl_row("c1", "shock", "shock_s1", "early_drop", 1)]
    units = {u["method_id"]: u for u in seed_average(rows)}
    assert set(units) == {"rl:fixed", "rl:shock"}
    assert units["rl:fixed"]["exact_match"] == 0.5 and units["rl:fixed"]["seeds_averaged"] == 2
    assert units["rl:shock"]["exact_match"] == 1


def test_seed_variation_pairs_within_checkpoint():
    rows = []
    for ck, (e, l) in {"s1": (1, 0), "s2": (1, 1)}.items():
        for case in ("c1", "c2"):
            rows += [rl_row(case, "fixed", ck, "early_drop", e), rl_row(case, "fixed", ck, "late_drop", l)]
    v = seed_variation(rows)["late_minus_early"]["synthetic_code|rl:fixed"]
    assert v["per_checkpoint"] == {"s1": -1.0, "s2": 0.0}
    assert v["mean"] == -0.5


def test_matrix_audit_reports_a_checkpoint_that_never_ran():
    jobs = matrix_jobs(DECISIONS, [("synthetic", "syn-x", ["c1"])])
    slots = {"<T2 checkpoint index entry 1/2>": {"checkpoint_id": "fixed_s1", "training_setting": "fixed",
                                                 "policy_seed": 1, "checkpoint_sha256": "a"},
             "<T2 checkpoint index entry 2/2>": {"checkpoint_id": "shock_s1", "training_setting": "shock",
                                                 "policy_seed": 1, "checkpoint_sha256": "b"}}
    rows = [{"case_id": j["case_id"], "prompt_version": j["prompt_version"], "method_id": j["method_id"],
             "schedule_id": j["schedule_id"], "checkpoint_id": slots[j["checkpoint"]]["checkpoint_id"] if j["checkpoint"] else None,
             "status": "ok"} for j in jobs if j["checkpoint"] != "<T2 checkpoint index entry 2/2>"]
    slot2 = [j for j in jobs if j["checkpoint"] == "<T2 checkpoint index entry 2/2>"]
    methods, schedules = ["full_cache", "sink_recent", "random", "rl"], ["early_drop", "late_drop"]
    _, _, missing, unexpected, duplicates = completeness(rows, methods, schedules, jobs=jobs, slots=slots)
    assert len(missing) == len(slot2) == 2 and not unexpected and not duplicates
    assert all(m[4] == "shock_s1" for m in missing)
    # without the matrix, checkpoints are inferred from rows and the absent one goes unnoticed
    _, _, missing_inferred, _, _ = completeness(rows, methods, schedules)
    assert missing_inferred == []
