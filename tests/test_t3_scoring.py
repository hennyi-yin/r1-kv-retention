import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from t3.scoring import normalize_answer, pilot_code, qa_exact, qa_f1, score, strict_code  # noqa: E402
from t3.schedules import TEST_SCHEDULES, capacities, check_matched_pair, nominal_budget  # noqa: E402
from t3.analysis import paired_bootstrap  # noqa: E402


def test_strict_code_protocol_examples():
    gold = ["0427"]
    assert strict_code(" 0427\n", gold) == 1
    for wrong in ["427", "Code: 0427", "0427 or 9031", "", "04270", "０４２７", "0427."]:
        assert strict_code(wrong, gold) == 0, wrong


def test_pilot_rule_differs_from_strict():
    assert pilot_code("Code: 0427", ["0427"]) == 1
    assert strict_code("Code: 0427", ["0427"]) == 0
    assert pilot_code("9031 then 0427", ["0427"]) == 0


def test_qa_normalization_protocol_examples():
    aliases = ["the Pacific Ocean", "Pacific"]
    assert qa_exact("Pacific Ocean.", aliases) == 1
    assert qa_exact("Pacific", aliases) == 1
    assert qa_exact("Atlantic Ocean", aliases) == 0
    assert qa_exact("", aliases) == 0
    assert qa_exact("The", aliases) == 0  # normalizes to empty
    assert normalize_answer("  An   Apple, the Pie! ") == "apple pie"


def test_qa_f1_secondary():
    assert qa_f1("Pacific Ocean", ["the Pacific Ocean"]) == 1.0
    assert 0 < qa_f1("the cold Pacific", ["Pacific Ocean"]) < 1
    assert qa_f1("", ["x"]) == 0


def test_score_dispatch_and_alias_validation():
    assert score("synthetic_code", "1234", ["1234"])["exact_match"] == 1
    assert score("squad_qa", "Paris", ["Paris"])["exact_match"] == 1
    for bad in ([], [""], [3]):
        try:
            score("squad_qa", "x", bad)
        except ValueError:
            continue
        raise AssertionError(bad)


def test_schedules_match_protocol_worked_example():
    report = check_matched_pair()
    assert report["pass"]
    assert report["low_chunks"] == {"early_drop": [6, 7, 8, 9], "late_drop": [10, 11, 12, 13]}
    assert nominal_budget("fixed_448") == 458752
    for s in TEST_SCHEDULES:
        assert len(capacities(s)) == 16


def test_protocol_aligned_block_occupancy_example():
    """Aligned-block arithmetic from the protocol: post-append sums 5,056 vs fixed_448."""
    def post_append(caps):
        resident, out = 0, []
        for cap in caps:
            resident = min(resident, cap)
            resident = min(resident + 64, cap)
            out.append(resident)
        return out
    early, late = post_append(capacities("early_drop")), post_append(capacities("late_drop"))
    assert sum(early) == sum(late) == 5056
    assert early[-1] == 512 and late[-1] == 384
    assert 64 * sum(post_append(capacities("fixed_448"))) == 372736


def test_bootstrap_strata_and_clusters():
    diffs = [1, 0, 0, -1, 1, 1]
    strata = ["a", "a", "b", "b", "c", "c"]
    r = paired_bootstrap(diffs, strata, 500, 1)
    assert abs(r["estimate"] - 1 / 3) < 1e-9 and r["ci95"][0] <= r["estimate"] <= r["ci95"][1]
    c = paired_bootstrap(diffs, strata, 500, 1, cluster=True)
    assert c["n_groups"] == 3 and c["resampling"] == "article clusters"
    assert paired_bootstrap(diffs, strata, 200, 7) == paired_bootstrap(diffs, strata, 200, 7)
