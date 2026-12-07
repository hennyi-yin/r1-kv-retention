"""v3 analysis: BF16 audit, seed averaging, references, Holm, equivalence and budget-matched contrasts."""
import copy
import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import t3_v3_analysis as A  # noqa: E402
from t3.analysis import paired_bootstrap  # noqa: E402

SPEC = json.loads((ROOT / "artifacts" / "t3_v3" / "analysis_spec.json").read_text(encoding="utf-8"))
SCHEDULES = SPEC["schedules"]
SEEDS = [7917, 15511, 29009]


def make_rows(precision="bf16", trained="bf16"):
    rng = random.Random(0)
    rows = []

    def add(case, stratum, method, schedule, em, ck=None, seed=None, setting=None):
        rows.append({"status": "ok", "task_id": "synthetic_priority", "case_id": case, "prompt_version": "synp-v3-x",
                     "method_id": method, "schedule_id": schedule, "exact_match": em, "position_stratum": stratum,
                     "article_id": None, "run_config_id": "run_config_x.json", "checkpoint_id": ck,
                     "checkpoint_slot": ck and "slot", "training_setting": setting, "policy_seed": seed,
                     "nominal_prefix_budget": 448 * 1024, "token_weighted_prefix_occupancy": 400 * 1024,
                     "resident_tokens_at_query": 430, "resident_kv_bytes_at_query": 430 * 28672})

    for i in range(24):
        case, stratum = f"synp-v3-{53000 + i}", ["first", "middle", "last"][i % 3]
        add(case, stratum, "full_cache", None, 1.0)
        for s in SCHEDULES:
            add(case, stratum, "oracle", s, 1.0)
            add(case, stratum, "sink_recent", s, float(rng.random() < .3))
            add(case, stratum, "k_norm", s, float(rng.random() < .4))
            for seed in SEEDS:
                add(case, stratum, "rl", s, float(rng.random() < .8), f"v3-main-shock-s{seed}-best", seed, "shock")
                add(case, stratum, "untrained", s, float(rng.random() < .4), f"v3-main-shock-s{seed}-initial", seed, "shock")
                add(case, stratum, "rl", s, float(rng.random() < .5), f"v3-ablation-shock-s{seed}-best", seed, "shock")
    configs = {"run_config_x.json": {"precision": precision, "checkpoint_slots": {"slot": {"precision": trained}}}}
    return rows, configs


def spec_with_baseline():
    return {**copy.deepcopy(SPEC), "validation_selected_baseline": "k_norm", "bootstrap_resamples": 2000}


def test_non_bf16_runs_or_checkpoints_reject_the_batch():
    for kwargs in ({"precision": "fp16"}, {"trained": "fp16"}, {"trained": None}):
        rows, configs = make_rows(**kwargs)
        with pytest.raises(SystemExit, match="rejected"):
            A.analyze(rows, configs, spec_with_baseline())
    rows, configs = make_rows()
    with pytest.raises(SystemExit, match="missing_run_config"):
        A.analyze([{**rows[0], "run_config_id": "other.json"}] + rows[1:], configs, spec_with_baseline())
    with pytest.raises(SystemExit, match="duplicate"):
        A.analyze(rows + rows[:1], configs, spec_with_baseline())


def test_bootstrap_matches_the_t3_m2_implementation():
    rng = random.Random(1)
    diffs = [rng.choice([-1, 0, 1]) for _ in range(60)]
    groups = [["first", "middle", "last"][i % 3] for i in range(60)]
    ours = A.bootstrap(diffs, groups, 3000, 20261124, False)
    theirs = paired_bootstrap(diffs, groups, 3000, 20261124, False)
    assert ours["ci95"] == theirs["ci95"] and ours["estimate"] == theirs["estimate"]
    assert 0 <= ours["p_two_sided"] <= 1


def test_holm_step_down():
    res = A.holm([{"p_two_sided": p} for p in (0.01, 0.04, 0.03)], 0.05)
    assert [round(r["p_holm"], 6) for r in res] == [0.03, 0.06, 0.06]
    assert [r["reject_at_alpha"] for r in res] == [True, False, False]


def test_equivalence_verdicts():
    assert A.equivalence({"ci95": [-0.03, 0.04]}, 0.05)["verdict"] == "equivalent"
    assert A.equivalence({"ci95": [0.01, 0.09]}, 0.05)["verdict"] == "different"
    assert A.equivalence({"ci95": [-0.02, 0.07]}, 0.05)["verdict"] == "inconclusive"


def test_tables_average_seeds_and_keep_references_apart():
    rows, configs = make_rows()
    out = A.analyze(rows, configs, spec_with_baseline())
    assert not any("|oracle|" in k or "|full_cache|" in k for k in out["main_table"])
    assert "synthetic_priority|oracle|early_drop" in out["references_not_ranked"]
    cell = out["main_table"]["synthetic_priority|rl:main:shock|early_drop"]
    assert set(cell["per_seed"]) == {str(s) for s in SEEDS} and cell["cases"] == 24
    by_case = {}
    for r in rows:
        if r["method_id"] == "rl" and r["checkpoint_id"].startswith("v3-main") and r["schedule_id"] == "early_drop":
            by_case.setdefault(r["case_id"], []).append(r["exact_match"])
    assert abs(cell["em"] - sum(sum(v) / 3 for v in by_case.values()) / 24) < 1e-12
    names = [c["name"] for c in out["holm_family"]]
    assert len(names) == 3 and all("p_holm" in c for c in out["holm_family"])
    assert out["holm_family"][0]["b"] == "k_norm"
    pairs = {(c["method"], c["comparison"]) for c in out["budget_matched"]}
    assert ("rl:main:shock", "early_drop - late_drop") in pairs and ("sink_recent", "late_drop - fixed_448") in pairs
    assert out["residency"]["synthetic_priority|sink_recent|fixed_448"]["mean_resident_prefix_tokens"] == 400


def test_family_waits_for_the_validation_selected_baseline():
    rows, configs = make_rows()
    out = A.analyze(rows, configs, {**SPEC, "validation_selected_baseline": None, "bootstrap_resamples": 200})
    assert out["holm_family"] == [] and "not declared" in out["holm_note"]


def test_missing_policies_are_listed_not_dropped():
    rows, configs = make_rows()
    out = A.analyze(rows, configs, spec_with_baseline())
    statuses = {c["name"]: c["status"] for c in out["not_run"]}
    assert statuses["fixed-regime policy vs baseline"] == "no rows"  # only shock policies in this fixture
    rows = [r for r in rows if not (r["checkpoint_id"] or "").startswith("v3-ablation")]
    with pytest.raises(SystemExit, match="incomplete"):
        A.analyze(rows, configs, spec_with_baseline())
