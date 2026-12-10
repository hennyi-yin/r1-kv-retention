"""Supplemental scope, seed pairing, leakage and fail-before-model guards."""
import copy
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import t2_supp_design as D
import t2_supp_probe as P
import t2_supp_stats as S
import t2_supp_train as T


def test_exact_three_comparisons_have_shared_shock_and_no_extra_family():
    spec = D.load_json(D.ART / "analysis_spec.json")
    assert [(c["a"], c["b"]) for c in spec["primary_contrasts"]] == [
        ("shock", "fixed"), ("shock", "episode_random"), ("shock", "projection_masked")]
    assert spec["cases"] == 192 and len(spec["trajectories"]) == 6 and len(spec["seeds"]) == 8
    assert spec["statistics_driver_sha256"] == D.sha(ROOT / "tools/t2_supp_stats.py")


def test_matrix_reuses_twelve_and_adds_twenty_without_method_changes():
    m = T.verify_matrix()
    assert sum(j["origin"] == "new_training" for j in m["jobs"]) == 20
    assert sum(j["origin"] == "reuse_original" for j in m["jobs"]) == 12
    assert len(set(m["new_seeds"] + m["original_seeds"])) == 8
    assert sum(j["config"]["updates"] for j in m["jobs"] if j["origin"] == "new_training") == 960
    assert all(j["config"]["validation_schedules"] == ["fixed_448", "id_shock"] for j in m["jobs"])


@pytest.mark.parametrize("change", ["missing", "duplicate", "method", "reused_checkpoint"])
def test_bad_matrix_rejected_before_model(tmp_path, change, monkeypatch):
    m = copy.deepcopy(D.load_json(T.MATRIX))
    if change == "missing": m["jobs"].pop()
    elif change == "duplicate": m["jobs"][-1] = m["jobs"][0]
    elif change == "method": m["jobs"][0]["config"]["learning_rate"] *= 2
    else: m["jobs"][0]["reused_checkpoint"]["checkpoint_sha256"] = "0" * 64
    path = tmp_path / "matrix.json"; path.write_text(json.dumps(m))
    original_load = T.load_json
    def read_with_matching_manifest(p):
        value = original_load(p)
        if Path(p) == T.ART / "analysis_spec.json":
            value = {**value, "training_matrix_sha256": T.sha(path)}
        return value
    monkeypatch.setattr(T, "load_json", read_with_matching_manifest)
    with pytest.raises(ValueError): T.verify_matrix(path)


def test_gate_binding_is_separate_and_refuses_reused_jobs_and_stale_wrapper(tmp_path, monkeypatch):
    gate = ROOT / "artifacts/t1_delivery_20261209/evidence/gate.json"
    fr = tmp_path / "freeze.json"
    result = T.bind(gate, fr)
    assert len(result["jobs"]) == 20
    with pytest.raises(FileExistsError): T.bind(gate, fr)
    m = T.verify_matrix(); new = next(j for j in m["jobs"] if j["origin"] == "new_training")
    assert T.checked_job(fr, gate, ROOT / new["config_path"]) == new["config"]
    old = next(j for j in m["jobs"] if j["origin"] == "reuse_original")
    path = tmp_path / "old.json"; path.write_text(json.dumps(old["config"]))
    with pytest.raises(ValueError, match="20 frozen"): T.checked_job(fr, gate, path)
    actual = T.binding()
    monkeypatch.setattr(T, "binding", lambda: {**actual, "tools/t2_supp_train.py": "changed"})
    with pytest.raises(ValueError, match="Stale"): T.checked_job(fr, gate, ROOT / new["config_path"])


def test_signflip_never_invents_zero_p_and_requires_direction():
    _, p, adjusted = S.signflip(np.ones((8, 3)))
    assert np.all(p == 2 / 256) and np.all(adjusted == 6 / 256)
    estimate, p2, _ = S.signflip(-np.ones((8, 3)))
    assert np.all(estimate < 0) and np.array_equal(p, p2)
    _, p0, _ = S.signflip(np.zeros((8, 3)))
    assert np.all(p0 == 1)


def test_holm_matches_known_family_and_batch():
    p = np.array([.01, .04, .03])
    assert np.allclose(S.holm(p), [.03, .06, .06])
    assert np.allclose(S.holm(np.stack([p, p])), np.stack([S.holm(p)] * 2))


def test_duplicating_case_rows_does_not_manufacture_more_training_seeds():
    d = np.arange(8)[:, None, None] * np.ones((8, 12, 3))
    a = S.crossed_intervals(d, ["a"] * 12, resamples=1000)
    b = S.crossed_intervals(np.repeat(d, 10, axis=1), ["a"] * 120, resamples=1000)
    assert np.allclose(a, b) and np.all(a[:, 0] < a[:, 1])


def test_scores_reject_missing_seed_or_nonbinary_values():
    with pytest.raises(ValueError): S.analyze(np.zeros((7, 12, 6, 4)), ["first"] * 12)
    with pytest.raises(ValueError): S.analyze(np.ones((8, 12, 6, 4)) * .5, ["first"] * 12)


def test_probe_split_disjoint_and_permutation_preserves_each_context():
    data = P.datasets()
    a = {r["context_hash"] for r in data["train"][1].values()}
    b = {r["context_hash"] for r in data["development"][1].values()}
    assert len(a) == 256 and len(b) == 96 and not a & b
    y = np.arange(12); g = np.repeat(["a", "b", "c"], 4)
    shuffled = P.permute_context(y, g, np.random.default_rng(7))
    assert all(set(shuffled[g == c]) == set(y[g == c]) for c in set(g))


def test_power_does_not_claim_unmeasured_policy_performance_or_guaranteed_power():
    p = D.load_json(D.ART / "power.json")
    assert p["null_calibration_pass"] and not p["adequate_power_for_5pp_guaranteed"]
    assert len(p["records"]) == 30 and p["selected_cases"] == 192
    assert all(0 <= q <= 1 for r in p["records"] for q in r["test_power_per_contrast"])
