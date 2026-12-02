"""Synthetic fixtures validate aggregation only; these are not Qwen results."""
import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from t2_analyze_pilot import BASELINES, REGIMES, SCHEDULES, inspect, summarize


def fixture(root):
    root.mkdir()
    (root / "m2_audit.json").write_text(json.dumps({"pass": True, "complete_real_runs": 3}))
    for regime in REGIMES:
        folder = root / "runs" / ("m2-" + regime + "-s7917"); folder.mkdir(parents=True)
        checkpoint = (regime + "-fixture-only").encode()
        (folder / "best.pt").write_bytes(checkpoint)
        checkpoint_sha = hashlib.sha256(checkpoint).hexdigest()
        (folder / "config.json").write_text(json.dumps({"regime": regime, "episodes": 96, "policy_seed": 7917}))
        (folder / "integrity.json").write_text(json.dumps({"pass": True}))
        evaluation = root / "evaluation" / regime; evaluation.mkdir(parents=True)
        methods = ["policy"] + (BASELINES if regime == "shock" else [])
        records, rows = [], []
        for schedule in SCHEDULES:
            for method in methods:
                correct = method == "full" or (regime == "shock" and method == "policy" and schedule == "early_ood")
                rows.append({"schedule_id": schedule, "method": method, "n": 32, "accuracy": float(correct)})
                for i in range(32):
                    records.append({"schedule_id": schedule, "method": method, "case_id": f"case-{i}",
                        "split": "validation", "regime": "shock",  # legacy field is deliberately uninformative
                        "scorer_version": "synthetic-extracted-code-v1", "checkpoint_sha256": checkpoint_sha,
                        "correct": correct, "reward": float(correct), "case_content_sha256": f"content-{i}",
                        "schedule_stats": {"minimum": 1, "maximum": 2, "weighted_budget": 10, "tokens": 1},
                        "no_resurrection": True, "seconds": 1,
                        "trace": [{"resident": 1, "before_forward_resident": 1, "capacity": 2}]})
        (evaluation / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
        (evaluation / "summary.json").write_text(json.dumps({"split": "validation", "backend": {"backend": "qwen_cuda"}, "rows": rows}))
    return root


def test_pilot_keeps_case_and_seed_counts_separate(tmp_path):
    root = fixture(tmp_path / "run")
    report = summarize(root, tmp_path / "summary", plots=False)
    assert report["independent_cases"] == 32
    assert report["eval_episodes"] == 896
    assert report["policy_training_seeds"] == [7917]
    assert report["primary_shock_minus_episode_random"]["estimate"] == 0.5
    assert report["primary_shock_minus_episode_random"]["case_bootstrap_95_ci"] == [0.5, 0.5]
    assert report["primary_shock_minus_episode_random"]["degenerate_empirical_distribution"]
    assert not report["primary_shock_minus_episode_random"]["valid_for_equivalence_claim"]
    assert "validation" in report["inference_warning"]


@pytest.mark.parametrize("mutation", ["duplicate", "missing", "task", "checkpoint"])
def test_pilot_rejects_bad_joins_and_mismatched_provenance(tmp_path, mutation):
    root = fixture(tmp_path / "run")
    path = root / "evaluation/fixed/episodes.jsonl"
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    if mutation == "duplicate": rows.append(rows[0])
    elif mutation == "missing": rows.pop()
    elif mutation == "task": rows[0]["case_content_sha256"] = "changed"
    else: rows[0]["checkpoint_sha256"] = "wrong"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError): inspect(root)


def test_pilot_rejects_unmatched_early_late_budget(tmp_path):
    root = fixture(tmp_path / "run")
    for regime in REGIMES:
        path = root / "evaluation" / regime / "episodes.jsonl"
        rows = [json.loads(s) for s in path.read_text().splitlines()]
        for row in rows:
            if row["schedule_id"] == "late_ood": row["schedule_stats"]["weighted_budget"] = 11
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match="Early/late"): inspect(root)
