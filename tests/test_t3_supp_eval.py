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

ASPEC, MATRIX = E.declared()
SEEDS = ASPEC["seeds"]


@pytest.fixture(scope="module")
def plan_jobs():
    return E.build_plan("development", SEEDS, 9)


def make_rows(plan, jobs, rate):
    """Scored rows for every job; ``rate(group or method)`` is the probability of a correct answer."""
    strata = {l["case_id"]: l["position_stratum"]
              for l in read_jsonl(S.ART / "data" / "development" / "labels.jsonl.gz")}
    rng = random.Random(0)
    slots = {sid: {"checkpoint_sha256": s["checkpoint_sha256"] or f"new-{sid}", "checkpoint_id": f"{s['run_id']}-best",
                   "run_id": s["run_id"], "training_stage": s["stage"], "training_setting": s["regime"],
                   "policy_seed": s["policy_seed"], "group": s["group"],
                   "index": {"path": "index.json", "sha256": "audited"}} for sid, s in plan["slots"].items()}
    config = {"plan_id": plan["plan_id"], "matrix_hash": plan["matrix_hash"], "precision": "bf16",
              "split": plan["split"], "model_assets": plan["expected_model_assets"]["assets"],
              "checkpoint_slots": slots}
    rows = []
    for j in jobs:
        s = plan["slots"].get(j["slot"])
        caps = plan["trajectories"].get(j["schedule_id"])
        row = {k: j[k] for k in ("task_id", "case_id", "prompt_version", "method_id", "schedule_id")}
        row |= {"status": "ok", "plan_id": plan["plan_id"], "split": plan["split"], "run_config_id": "c.json",
                "checkpoint_slot": j["slot"],
                "exact_match": int(rng.random() < rate(s["group"] if s else j["method_id"])), "evidence_retained": True,
                "position_stratum": strata[j["case_id"]],
                "prefix_trace": [{"capacity": c, "resident_tokens_after_append": r}
                                 for c, r in zip(caps, S.residency(caps))] if caps else []}
        if s:
            c = slots[j["slot"]]
            row |= {"checkpoint_sha256": c["checkpoint_sha256"], "checkpoint_id": c["checkpoint_id"],
                    "training_precision": "bf16",
                    "training_stage": s["stage"], "training_setting": s["regime"], "policy_seed": s["policy_seed"]}
        rows.append(row)
    return rows, {"c.json": config}


# ---------------------------------------------------------------- plan

def test_plan_is_the_full_crossing(plan_jobs):
    plan, jobs = plan_jobs
    assert plan["jobs_by_method"] == {"full_cache": 9, "sink_recent": 54, "k_norm": 54, "random": 54,
                                      "position_prior": 54, "rl": 9 * 6 * 4 * 8}
    assert len({R.job_key(j) for j in jobs}) == len(jobs)
    assert {s["group"] for s in plan["slots"].values()} == set(ASPEC["groups"])
    assert list(plan["trajectories"]) == S.trajectory_ids(load_json(S.SPEC))


def test_scope_matches_the_budget_and_spec():
    assert 192 * (1 + 6 * (len(E.HEURISTICS) + len(ASPEC["groups"]) * len(SEEDS))) == 41664
    assert len(SEEDS) == 8 and SEEDS == MATRIX["original_seeds"] + MATRIX["new_seeds"]


@pytest.mark.parametrize("seeds", [[1], [7917, 7917]])
def test_undeclared_or_repeated_seeds_are_refused(seeds):
    with pytest.raises(SystemExit):
        E.build_plan("development", seeds)


def test_final_plan_cannot_be_a_subset():
    with pytest.raises(SystemExit):
        E.build_plan("final", SEEDS[:3])


def test_changed_statistics_are_refused(monkeypatch, tmp_path):
    other = tmp_path / "stats.py"
    other.write_text("changed")
    monkeypatch.setattr(E, "STATS", other)
    with pytest.raises(SystemExit, match="statistics"):
        E.declared()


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


def test_checkpoints_must_match_the_matrix(plan_jobs):
    from t2.protocol import digest
    plan, _ = plan_jobs
    seed = MATRIX["new_seeds"][0]
    slot = plan["slots"][f"main:shock:s{seed}:best"]
    config = next(j["config"] for j in MATRIX["jobs"] if j["run_id"] == slot["run_id"])
    backend = {"backend": "qwen_cuda", "model_revision": E.MODEL_REVISION, "precision": "bf16",
               "verified_model_assets": plan["expected_model_assets"]["assets"]}
    payload = {"config": config, "config_sha256": slot["config_sha256"], "backend": backend, "completed_updates": 40}
    entry = {"run_id": slot["run_id"], "config_sha256": slot["config_sha256"], "backend": backend, "selection_update": 40}
    assert digest(config) == slot["config_sha256"]
    assert E.checkpoint_problems(slot, entry, "sha", payload, plan) == []
    for k, v in (("updates", 64), ("content_features", False), ("data_seed", 5), ("policy_seed", 7917)):
        assert E.checkpoint_problems(slot, entry, "sha", {**payload, "config": {**config, k: v}}, plan)
    assert E.checkpoint_problems(slot, entry, "sha", {**payload, "completed_updates": 48}, plan)
    for k, v in (("precision", "fp16"), ("mock_NOT_LLM", True), ("verified_model_assets", {})):
        other = {**backend, k: v}
        assert E.checkpoint_problems(slot, {**entry, "backend": other}, "sha", {**payload, "backend": other}, plan)
    for other in ("main:fixed", "ablation:shock"):
        assert E.checkpoint_problems(plan["slots"][f"{other}:s{seed}:best"], entry, "sha", payload, plan)


def test_reused_checkpoints_must_be_the_declared_files(plan_jobs):
    plan, _ = plan_jobs
    for sid, s in plan["slots"].items():
        assert bool(s["checkpoint_sha256"]) == (s["policy_seed"] in MATRIX["original_seeds"]), sid


def test_unpaired_groups_are_refused():
    torch = pytest.importorskip("torch")
    E.check_pairing({1: [("x", {"a": torch.zeros(2)}), ("y", {"a": torch.zeros(2)})]})
    with pytest.raises(SystemExit, match="initial weights"):
        E.check_pairing({1: [("x", {"a": torch.zeros(2)}), ("y", {"a": torch.ones(2)})]})


# ---------------------------------------------------------------- analysis

def test_primary_numbers_equal_t2s_own_analysis(plan_jobs):
    """Same estimates, p values and intervals as T2's analyze() on the raw score tensor."""
    plan, jobs = plan_jobs
    rows, configs = make_rows(plan, jobs, lambda n: {"shock": 0.9, "fixed": 0.7}.get(n, 0.8))
    em, strata, _ = A.collect(plan, rows)
    cases, trajectories = sorted(strata), list(plan["trajectories"])
    scores = [[[[em[g][s][c][t] for g in A.T2.GROUPS] for t in trajectories] for c in cases] for s in SEEDS]
    theirs = A.T2.analyze(scores, [strata[c] for c in cases])["contrasts"]
    ours = A.analyze(plan, jobs, rows, configs, ASPEC, MATRIX)["holm_family"]
    for a, b in zip(ours, theirs, strict=True):
        assert a["name"] == b["name"] and a["estimate"] == pytest.approx(b["estimate"])
        assert (a["p"], a["p_holm"]) == pytest.approx((b["p_two_sided_exact_signflip"], b["p_holm"]))
        assert a["ci95"] == pytest.approx(b["ci95_crossed_seed_case"])
        assert list(a["per_seed"].values()) == pytest.approx(b["seed_differences"])
        assert (a["supported"], a["supported_for_new_cases"]) == (b["benchmark_superiority_supported"],
                                                                  b["case_distribution_support"])


def test_spec_contrasts_equal_t2s_code():
    assert [(c["name"], c["a"], c["b"]) for c in ASPEC["primary_contrasts"]] == [
        (n, A.T2.GROUPS[i], A.T2.GROUPS[j]) for n, i, j in A.T2.CONTRASTS]


def test_claims_follow_the_declared_rules(plan_jobs, tmp_path):
    plan, jobs = plan_jobs
    rates = {"shock": 0.97, "fixed": 0.4, "episode_random": 0.4, "projection_masked": 0.97, "full_cache": 1.0}
    result = A.analyze(plan, jobs, *make_rows(plan, jobs, lambda n: rates.get(n, 0.2)), ASPEC, MATRIX)
    assert result["claims"]["shock_superiority"] == {"supported": True, "supported_for_new_cases": True}
    assert result["claims"]["projection_increment"]["supported"] is False
    assert not result["confirmatory"] and result["new_seeds"] == MATRIX["new_seeds"]
    text = A.tables(result)
    assert "DEVELOPMENT DATA" in text and "not established" in text
    pytest.importorskip("matplotlib")
    A.figures(result, tmp_path)
    assert (tmp_path / "em_by_trajectory.png").exists() and (tmp_path / "contrasts.png").exists()


def test_one_shock_contrast_is_not_enough(plan_jobs):
    plan, jobs = plan_jobs
    rates = {"shock": 0.95, "fixed": 0.3, "episode_random": 0.95, "projection_masked": 0.95}
    result = A.analyze(plan, jobs, *make_rows(plan, jobs, lambda n: rates.get(n, 0.2)), ASPEC, MATRIX)
    assert result["holm_family"][0]["supported"]
    assert result["claims"]["shock_superiority"]["supported"] is False


def test_a_worse_result_is_reported_as_worse(plan_jobs):
    plan, jobs = plan_jobs
    rates = {"shock": 0.3, "fixed": 0.95, "episode_random": 0.95, "projection_masked": 0.95}
    result = A.analyze(plan, jobs, *make_rows(plan, jobs, lambda n: rates.get(n, 0.2)), ASPEC, MATRIX)
    assert {r["verdict"] for r in result["holm_family"]} == {"a worse than b"}
    assert not any(c["supported"] for c in result["claims"].values())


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
        A.analyze(plan, jobs, rows, configs, ASPEC, MATRIX)


def reject(plan, jobs, rows, configs):
    """Both the check command's coverage and the analysis entry point refuse the batch."""
    assert any(E.coverage(plan, jobs, rows, configs).values())
    with pytest.raises(SystemExit, match="Batch rejected"):
        A.analyze(plan, jobs, rows, configs, ASPEC, MATRIX)


def test_fixture_batch_is_accepted(plan_jobs):
    plan, jobs = plan_jobs
    rows, configs = make_rows(plan, jobs, lambda n: 0.5)
    assert not any(E.coverage(plan, jobs, rows, configs).values())


@pytest.mark.parametrize("reused", [True, False])
def test_a_swapped_checkpoint_is_refused_even_with_its_config(plan_jobs, reused):
    """Rows and the run configuration changed together to one foreign checkpoint still disagree with the plan."""
    plan, jobs = plan_jobs
    rows, configs = make_rows(plan, jobs, lambda n: 0.5)
    sid = next(sid for sid, s in plan["slots"].items() if bool(s["checkpoint_sha256"]) == reused)
    entry = configs["c.json"]["checkpoint_slots"][sid]
    if reused:
        entry |= {"checkpoint_sha256": "foreign", "checkpoint_id": "foreign"}
    else:  # a new slot filled with another training run's checkpoint
        entry |= {"run_id": "other-run", "checkpoint_id": "other-run-best"}
    for r in rows:
        if r["checkpoint_slot"] == sid:
            r |= {k: entry[k] for k in ("checkpoint_sha256", "checkpoint_id")}
    assert not R.coverage(plan, jobs, rows, configs).get("wrong_checkpoint")  # the original check alone passes
    reject(plan, jobs, rows, configs)


def test_new_checkpoints_need_an_audited_index(plan_jobs):
    plan, jobs = plan_jobs
    rows, configs = make_rows(plan, jobs, lambda n: 0.5)
    sid = next(sid for sid, s in plan["slots"].items() if s["checkpoint_sha256"] is None)
    del configs["c.json"]["checkpoint_slots"][sid]["index"]
    reject(plan, jobs, rows, configs)


@pytest.mark.parametrize("split", ["final", "development", None, "missing"])
def test_rows_of_another_split_are_refused(plan_jobs, split):
    plan, jobs = plan_jobs
    rows, configs = make_rows(plan, jobs, lambda n: 0.5)
    for r in rows:
        if split == "missing":
            del r["split"]
        else:
            r["split"] = split
    reject(plan, jobs, rows, configs)


def test_a_final_report_needs_final_rows(plan_jobs):
    """A final-purpose plan with rows of the validation split is refused, not reported as confirmatory."""
    plan, jobs = plan_jobs
    rows, configs = make_rows(plan, jobs, lambda n: 0.5)
    final = {**plan, "purpose": "final", "split": "final"}
    reject(final, jobs, rows, configs)
    reject({**plan, "purpose": "final"}, jobs, rows, configs)  # final purpose but a validation split


def test_run_config_of_another_split_is_refused(plan_jobs):
    plan, jobs = plan_jobs
    rows, configs = make_rows(plan, jobs, lambda n: 0.5)
    configs["c.json"]["split"] = "final"
    reject(plan, jobs, rows, configs)
