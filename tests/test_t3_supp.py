"""Supplementary Task P trajectories and data (artifacts/t3_supp/spec.json)."""
import copy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import t3_supp as S  # noqa: E402
from t3.common import load_json, obj_hash, read_jsonl, sha256_text  # noqa: E402
from t3.schedules import capacities  # noqa: E402

SPEC = load_json(S.SPEC)


def test_six_matched_unseen_trajectories():
    caps, checks = S.check_trajectories(SPEC)
    assert len(caps) == 6 and all(checks.values())
    assert caps["twin_s4"] == [512] * 4 + [256, 256, 512, 512, 256, 256] + [512] * 6
    assert caps["ramp_s8"] == [512] * 8 + [384, 384, 256, 256, 384, 384] + [512] * 2


@pytest.mark.parametrize("change", [
    lambda r: r["shapes"].update(twin=[256, 256, 256, 256, 512, 512]),  # start 6 and 8 repeat early_drop / id_shock
    lambda r: r["shapes"].update(ramp=[384, 256, 256, 256, 384, 384]),  # budget no longer matched
    lambda r: r.update(start_chunks=[4, 6, 10]),                        # no recovery after the last drop
    lambda r: r.update(start_chunks=[4, 6])])
def test_rule_violations_are_refused(change):
    spec = copy.deepcopy(SPEC)
    change(spec["trajectory_rule"])
    with pytest.raises(SystemExit):
        S.check_trajectories(spec)


def test_undeclared_trajectory_is_refused():
    with pytest.raises(ValueError):
        S.capacity_plan("twin_s5")


def test_capacity_plan_rows():
    plan = S.capacity_plan("ramp_s6")
    assert len(plan) == 16 and plan[0] == {"start": 0, "end": 64, "capacity": 512}
    assert sum((r["end"] - r["start"]) * r["capacity"] for r in plan) == 458752


def test_committed_trajectories_match_the_spec():
    record = load_json(S.ART / "trajectories.json")
    assert record["spec_hash"] == obj_hash(SPEC)
    assert {t: r["capacities"] for t, r in record["trajectories"].items()} == {
        t: S.trajectory(SPEC, t) for t in S.trajectory_ids(SPEC)}


def test_residency_on_known_schedules():
    assert S.residency(capacities("early_drop"))[-1] == 512
    assert S.residency(capacities("late_drop"))[-1] == 384
    means = [sum(S.residency(capacities(s))) / 16 for s in ("fixed_448", "early_drop", "late_drop")]
    assert means == [364, 316, 316]


def test_development_data_is_committed_balanced_and_isolated():
    import json
    folder = S.ART / "data" / "development"
    man, cases, labels = load_json(folder / "manifest.json"), read_jsonl(folder / "inputs.jsonl.gz"), read_jsonl(folder / "labels.jsonl.gz")
    assert man["spec_hash"] == obj_hash(SPEC) and man["strata"] == {"first": 32, "middle": 32, "last": 32}
    assert [c["case_id"] for c in cases] == [f"synp-v3-{52300 + i}" for i in range(96)]
    for rows, key in [(cases, "inputs_hash"), (labels, "labels_hash")]:
        assert man[key] == "sha256:" + sha256_text(json.dumps(rows, separators=(",", ":"), sort_keys=True))
    for case, label in zip(cases, labels):
        S.tasks.validate_pair(case, label)
    others = set()
    for p in (ROOT / "artifacts").rglob("labels.jsonl.gz"):
        if S.ART not in p.parents:
            others |= {l["context_hash"] for l in read_jsonl(p)}
    others |= set(load_json(ROOT / "artifacts/t3_taskp/final_manifest.json")["context_hashes"].values())
    assert others and not others & {l["context_hash"] for l in labels}


def test_published_context_scan_covers_the_original_final():
    final = set(load_json(ROOT / "artifacts/t3_taskp/final_manifest.json")["context_hashes"].values())
    assert len(final) == 96 and final <= S.used_context_hashes()


def test_final_stays_closed_until_the_count_is_fixed():
    assert SPEC["data"]["final"]["cases"] is None
    spec = copy.deepcopy(SPEC)
    with pytest.raises(SystemExit):
        S.final_cases(spec)
    spec["data"]["final"]["cases"] = 100
    with pytest.raises(SystemExit):
        S.final_cases(spec)
    spec["data"]["final"]["cases"] = 192
    assert S.final_cases(spec) == 192
