"""Supplementary Task P evaluation runner and analysis (no GPU, no model)."""
import copy
import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import t3_supp as S  # noqa: E402
import t3_supp_analysis as A  # noqa: E402
import t3_supp_run as E  # noqa: E402
import t3_v3_run as R  # noqa: E402
from t3.common import load_json, read_jsonl  # noqa: E402

ASPEC = load_json(E.ANALYSIS_SPEC)
SEEDS = ASPEC["training"]["original_seeds"] + [1, 2]


@pytest.fixture(scope="module")
def plan_jobs():
    return E.build_plan("development", SEEDS, 9)


def make_rows(plan, jobs, rate):
    """Scored rows for every job; ``rate(arm or method)`` is the probability of a correct answer."""
    strata = {l["case_id"]: l["position_stratum"]
              for l in read_jsonl(S.ART / "data" / "development" / "labels.jsonl.gz")}
    rng = random.Random(0)
    config = {"plan_id": plan["plan_id"], "matrix_hash": plan["matrix_hash"], "precision": "bf16",
              "model_assets": plan["expected_model_assets"]["assets"],
              "checkpoint_slots": {sid: {"checkpoint_sha256": sid, "checkpoint_id": sid} for sid in plan["slots"]}}
    rows = []
    for j in jobs:
        s = plan["slots"].get(j["slot"])
        caps = plan["trajectories"].get(j["schedule_id"])
        row = {k: j[k] for k in ("task_id", "case_id", "prompt_version", "method_id", "schedule_id")}
        row |= {"status": "ok", "plan_id": plan["plan_id"], "run_config_id": "c.json", "checkpoint_slot": j["slot"],
                "exact_match": int(rng.random() < rate(s["arm"] if s else j["method_id"])), "evidence_retained": True,
                "position_stratum": strata[j["case_id"]],
                "prefix_trace": [{"capacity": c, "resident_tokens_after_append": r}
                                 for c, r in zip(caps, S.residency(caps))] if caps else []}
        if s:
            row |= {"checkpoint_sha256": j["slot"], "checkpoint_id": j["slot"], "training_precision": "bf16",
                    "training_stage": s["stage"], "training_setting": s["regime"], "policy_seed": s["policy_seed"]}
        rows.append(row)
    return rows, {"c.json": config}


# ---------------------------------------------------------------- plan

def test_plan_is_the_full_crossing(plan_jobs):
    plan, jobs = plan_jobs
    assert plan["jobs_by_method"] == {"full_cache": 9, "sink_recent": 54, "random": 54, "rl": 9 * 6 * 4 * 5}
    assert len({R.job_key(j) for j in jobs}) == len(jobs)
    assert {s["arm"] for s in plan["slots"].values()} == set(ASPEC["training"]["arms"])
    assert list(plan["trajectories"]) == S.trajectory_ids(load_json(S.SPEC))


def test_final_plan_waits_for_the_frozen_spec_and_new_seeds():
    full = {**ASPEC["training"], "new_seeds": [1, 2, 3, 4, 5]}
    for status, training in (("proposed", full), ("frozen", {**full, "new_seeds": None})):
        with pytest.raises(SystemExit):
            E.final_seeds({**ASPEC, "status": status, "training": training})
    for new in ([1, 2, 3, 4], [1, 2, 3, 4, 4], [1, 2, 3, 4, 7917], [1, 2, 3, 4, "5"]):
        with pytest.raises(SystemExit):
            E.final_seeds({**ASPEC, "status": "frozen", "training": {**ASPEC["training"], "new_seeds": new}})
    ok = {**ASPEC, "status": "frozen", "training": {**ASPEC["training"], "new_seeds": [1, 2, 3, 4, 5]}}
    assert E.final_seeds(ok) == [7917, 15511, 29009, 1, 2, 3, 4, 5]


def test_edited_plan_is_refused(plan_jobs, tmp_path):
    plan, jobs = copy.deepcopy(plan_jobs)
    path = tmp_path / "plan.json"
    E.dump_json(path, plan)
    E.write_jsonl(R.jobs_path(path), jobs)
    assert E.load_plan(path)[0]["plan_id"] == plan["plan_id"]
    plan["seeds"] = plan["seeds"][:3]
    E.dump_json(path, plan)
    with pytest.raises(SystemExit, match="identity"):
        E.load_plan(path)


# ---------------------------------------------------------------- checkpoints

def index(tmp_path, name, seeds, stage="main", **change):
    from t2v3.contract import VERSION
    from t2v3.storage import TRAINER_VERSION
    rows = [{"training_setting": r, "policy_seed": s, "status": "complete"} for s in seeds for r in ("fixed", "shock")]
    data = {"schema_version": VERSION, "trainer_version": TRAINER_VERSION, "stage": stage, "pass": True,
            "expected": len(rows), "checkpoints": rows, **change}
    path = tmp_path / name
    path.write_text(json.dumps(data), encoding="utf-8")
    return f"main={path}"


def test_original_and_new_indexes_are_joined(tmp_path):
    a, b = index(tmp_path, "a.json", [7917]), index(tmp_path, "b.json", [1, 2])
    assert len(E.read_indexes([a, b])) == 6
    with pytest.raises(SystemExit, match="more than one"):
        E.read_indexes([a, index(tmp_path, "c.json", [7917])])
    for bad in ({"pass": False}, {"expected": 3}, {"stage": "pilot"}):
        with pytest.raises(SystemExit):
            E.read_indexes([index(tmp_path, "d.json", [5], **bad)])


def test_checkpoint_training_settings_must_match_the_contract(plan_jobs):
    from t2v3.contract import matrix
    plan, _ = plan_jobs
    config = {**matrix("main")[-1], "run_id": "new-run", "policy_seed": 1, "action_seed": 70001}
    backend = {"backend": "qwen_cuda", "model_revision": E.MODEL_REVISION, "precision": "bf16",
               "verified_model_assets": plan["expected_model_assets"]["assets"]}
    payload = {"schema_version": config["schema_version"], "config": config, "config_sha256": "x", "backend": backend,
               "completed_updates": 40}
    entry = {"run_id": "new-run", "config_sha256": "x", "backend": backend, "selection_update": 40}
    slot = {"stage": "main", "regime": "shock", "policy_seed": 1}
    assert E.checkpoint_problems(slot, entry, payload, plan) == []
    for k, v in (("updates", 64), ("content_features", False), ("data_seed", 5)):
        assert E.checkpoint_problems(slot, entry, {**payload, "config": {**config, k: v}}, plan)
    assert E.checkpoint_problems({**slot, "policy_seed": 2}, entry, payload, plan)
    assert E.checkpoint_problems(slot, entry, {**payload, "completed_updates": 48}, plan)
    assert E.checkpoint_problems({**slot, "stage": "ablation"}, entry, payload, plan)  # features not masked


def test_unpaired_arms_are_refused():
    torch = pytest.importorskip("torch")
    w = {"a": torch.zeros(2)}
    E.check_pairing({1: [("x", 5, w), ("y", 5, {"a": torch.zeros(2)})]})
    for other in (("y", 6, w), ("y", 5, {"a": torch.ones(2)})):
        with pytest.raises(SystemExit, match="not paired"):
            E.check_pairing({1: [("x", 5, w), other]})


# ---------------------------------------------------------------- statistics

@pytest.mark.parametrize("t, df, p", [(2.364624, 7, 0.05), (12.7062, 1, 0.05), (1.959964, 1e6, 0.05),
                                      (3.0, 10, 0.013344), (-3.0, 10, 0.013344), (0, 5, 1.0)])
def test_t_distribution(t, df, p):
    assert A.t_two_sided(t, df) == pytest.approx(p, abs=2e-6)


def test_t_critical_inverts_the_p_value():
    for df in (2, 7, 35.5):
        assert A.t_two_sided(A.t_critical(0.05, df), df) == pytest.approx(0.05, abs=1e-9)


def simulate(rng, seeds, cases, sd_seed, sd_case, effect=0.0):
    a = [rng.gauss(0, sd_seed) for _ in range(seeds)]
    b = [rng.gauss(0, sd_case) for _ in range(cases)]
    return {s: {c: effect + a[s] + b[c] + rng.gauss(0, 0.2) for c in range(cases)} for s in range(seeds)}


def test_identical_seeds_do_not_shrink_the_interval():
    """Copying one seed adds no information: the interval must stay the one from the cases alone."""
    rng = random.Random(1)
    one = {c: rng.gauss(0.1, 0.3) for c in range(60)}
    strata = {c: 0 for c in one}
    r = A.crossed_test({s: one for s in range(8)}, strata)
    sd = A.statistics.stdev(one.values())
    assert r["se"] == pytest.approx(sd / 60 ** 0.5)
    assert r["df"] == pytest.approx(59)


def test_seed_only_variation_is_a_t_test_over_seeds():
    """When only seeds differ, more cases must not add confidence."""
    effects = [0.1, -0.02, 0.05, 0.0, 0.08, -0.04, 0.03, 0.06]
    se = A.statistics.stdev(effects) / 8 ** 0.5
    for cases in (30, 300):
        r = A.crossed_test({s: {c: e for c in range(cases)} for s, e in enumerate(effects)}, {c: 0 for c in range(cases)})
        assert r["se"] == pytest.approx(se) and r["df"] == pytest.approx(7)


@pytest.mark.parametrize("sd_seed, sd_case", [(0.0, 0.05), (0.03, 0.05), (0.02, 0.28)])
def test_false_positive_rate_is_controlled(sd_seed, sd_case):
    rng = random.Random(7)
    strata = {c: c % 3 for c in range(48)}
    hits = sum(A.crossed_test(simulate(rng, 8, 48, sd_seed, sd_case), strata)["p"] < 0.05 for _ in range(300))
    assert hits / 300 < 0.09


def test_a_seed_by_stratum_effect_is_not_counted_as_noise():
    """Seeds that differ by position must not inflate the residual that is subtracted."""
    strata = {c: c % 3 for c in range(30)}
    rng = random.Random(5)
    shift = {(s, k): rng.gauss(0, 0.1) for s in range(8) for k in range(3)}
    r = A.crossed_test({s: {c: shift[s, strata[c]] for c in strata} for s in range(8)}, strata)
    assert r["mean_squares"]["residual"] == pytest.approx(0, abs=1e-12) and r["df"] == pytest.approx(7)


def test_degrees_of_freedom_never_fall_below_the_seeds():
    rng = random.Random(3)
    for _ in range(50):
        r = A.crossed_test(simulate(rng, 5, 9, 0.0, 0.0, effect=0.5), {c: c % 3 for c in range(9)})
        assert r["df"] >= 4 and r["p"] < 0.05


def test_zero_difference_and_missing_cells():
    zero = {s: {c: 0.0 for c in range(5)} for s in range(3)}
    assert A.crossed_test(zero, {c: 0 for c in range(5)})["p"] == 1.0
    del zero[1][2]
    with pytest.raises(SystemExit):
        A.crossed_test(zero, {c: 0 for c in range(5)})


def test_holm_stops_at_the_first_acceptance():
    r = A.holm([{"p": 0.04}, {"p": 0.01}, {"p": 0.03}], 0.05)
    assert [x["reject"] for x in r] == [False, True, False]
    assert [x["p_holm"] for x in r] == pytest.approx([0.06, 0.03, 0.06])


# ---------------------------------------------------------------- analysis

def test_claims_follow_the_declared_rules(plan_jobs, tmp_path):
    plan, jobs = plan_jobs
    rates = {"shock": 0.97, "fixed": 0.4, "episode_random": 0.4, "shock_masked": 0.97, "full_cache": 1.0}
    result = A.analyze(plan, jobs, *make_rows(plan, jobs, lambda n: rates.get(n, 0.2)), ASPEC)
    assert result["claims"] == {"shock_better_than_both_controls": True, "projection_features_add_value": False}
    assert not result["confirmatory"] and result["new_seeds"] == [1, 2]
    text = A.tables(result)
    assert "DEVELOPMENT DATA" in text and "not established" in text
    pytest.importorskip("matplotlib")
    A.figures(result, tmp_path)
    assert (tmp_path / "em_by_trajectory.png").exists() and (tmp_path / "contrasts.png").exists()


def test_one_shock_contrast_is_not_enough(plan_jobs):
    plan, jobs = plan_jobs
    rates = {"shock": 0.95, "fixed": 0.3, "episode_random": 0.95, "shock_masked": 0.95}
    result = A.analyze(plan, jobs, *make_rows(plan, jobs, lambda n: rates.get(n, 0.2)), ASPEC)
    assert result["holm_family"][0]["verdict"] == "a better than b"
    assert result["claims"]["shock_better_than_both_controls"] is False


def test_a_worse_result_is_reported_as_worse(plan_jobs):
    plan, jobs = plan_jobs
    rates = {"shock": 0.3, "fixed": 0.95, "episode_random": 0.95, "shock_masked": 0.95}
    result = A.analyze(plan, jobs, *make_rows(plan, jobs, lambda n: rates.get(n, 0.2)), ASPEC)
    assert {r["verdict"] for r in result["holm_family"]} == {"a worse than b"}
    assert not any(result["claims"].values())


@pytest.mark.parametrize("fault", ["missing", "duplicate", "wrong_trajectory", "wrong_residency", "wrong_seed",
                                   "other_checkpoint", "other_plan", "error_row", "no_config"])
def test_incomplete_batches_are_rejected(plan_jobs, fault):
    plan, jobs = plan_jobs
    rows, configs = make_rows(plan, jobs, lambda n: 0.5)
    i = next(i for i, r in enumerate(rows) if r["checkpoint_slot"])
    r = rows[i]
    if fault == "missing":
        rows.pop(i)
    elif fault == "duplicate":
        rows.append(dict(r))
    elif fault == "wrong_trajectory":
        r["prefix_trace"] = [{**x, "capacity": 448} for x in r["prefix_trace"]]
    elif fault == "wrong_residency":
        r["prefix_trace"] = [{**x, "resident_tokens_after_append": 1} for x in r["prefix_trace"]]
    elif fault == "wrong_seed":
        r["policy_seed"] = 999
    elif fault == "other_checkpoint":
        r["checkpoint_sha256"] = "other"
    elif fault == "other_plan":
        r["plan_id"] = "other"
    elif fault == "error_row":
        r["status"] = "error"
    else:
        configs = {}
    with pytest.raises(SystemExit, match="Batch rejected"):
        A.analyze(plan, jobs, rows, configs, ASPEC)
