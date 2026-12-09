"""v3 report: tables, figures and failure-example templates follow the frozen spec and never mix scopes."""
import gzip
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import t3_v3_analysis as A  # noqa: E402
import t3_v3_report as R  # noqa: E402

SEEDS = [7917, 15511, 29009]
STRATA = ["first", "middle", "last"]
LAYOUT = {
    "synthetic_priority": (["sink_recent", "k_norm", "random", "position_prior", "oracle"],
                           [("rl", "main", "shock", "best"), ("rl", "main", "fixed", "best"),
                            ("rl", "main", "episode_random", "best"), ("rl", "ablation", "shock", "best"),
                            ("untrained", "main", "shock", "initial"), ("rl", "control", "fixed", "best")]),
    "synthetic_code": (["sink_recent", "k_norm", "random", "position_prior"], [("rl", "control", "fixed", "best")]),
    "squad_qa": (["sink_recent", "k_norm", "random"], [("rl", "main", g, "best") for g in ("shock", "fixed", "episode_random")]),
}


def em(*key):
    return int(hashlib.sha256("|".join(map(str, key)).encode()).hexdigest(), 16) % 2


def make_rows(split="validation", cases=6):
    rows = []
    for task, (baselines, policies) in LAYOUT.items():
        for c in range(cases):
            case = f"{task}-{c}"
            common = {"task_id": task, "case_id": case, "prompt_version": f"{task}-pv", "split": split, "status": "ok",
                      "run_config_id": "run_config_x.json", "position_stratum": None if task == "squad_qa" else STRATA[c % 3],
                      "article_id": f"article{c % 3}" if task == "squad_qa" else None, "target_record_index": c,
                      "deleted_positions_count": 512}
            refs = [("full_cache", None)] + ([("closed_book", None)] if task == "squad_qa" else [])
            for method, schedule in refs:
                rows.append({**common, "method_id": method, "schedule_id": schedule, "exact_match": 1,
                             "prediction_raw": " gold", "evidence_retained": True})
            for s in A.load_json(A.SPEC)["schedules"]:
                for method in baselines:
                    e = em(task, case, method, s)
                    rows.append({**common, "method_id": method, "schedule_id": s, "exact_match": e,
                                 "prediction_raw": f" {e}", "evidence_retained": bool(e)})
                for method, stage, regime, which in policies:
                    for seed in SEEDS:
                        e = em(task, case, stage, regime, seed, s)
                        rows.append({**common, "method_id": method, "schedule_id": s, "exact_match": e,
                                     "checkpoint_id": f"v3-{stage}-{regime}-s{seed}-{which}", "policy_seed": seed,
                                     "training_precision": "bf16", "prediction_raw": f" {e}", "evidence_retained": bool(e)})
    return rows


@pytest.fixture
def setup(tmp_path):
    spec = {**A.load_json(A.SPEC), "bootstrap_resamples": 50}
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    rows = make_rows()
    scored = tmp_path / "scored.jsonl"
    scored.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    summary = A.analyze(rows, {"run_config_x.json": {"precision": "bf16"}}, spec)
    summary_path = tmp_path / "summary.json"
    A.dump_json(summary_path, summary)
    labels = tmp_path / "labels.jsonl.gz"
    with gzip.open(labels, "wt", encoding="utf-8") as f:
        for task in LAYOUT:
            for c in range(6):
                f.write(json.dumps({"case_id": f"{task}-{c}", "prompt_version": f"{task}-pv", "gold_aliases": ["gold"]}) + "\n")

    def args(**kw):
        base = dict(scope="validation", summary=str(summary_path), scored=[str(scored)], labels=[str(labels)],
                    spec=str(spec_path), per_group=2, output=str(tmp_path / "out"))
        return SimpleNamespace(**(base | kw))
    return args, rows, spec, tmp_path


def test_report_writes_tables_figures_and_templates(setup):
    args, rows, spec, tmp = setup
    report = R.build(args())
    out = tmp / "out"
    names = {"tables.md", "contrasts.png", "failure_examples.jsonl", "failure_examples.md"} | \
        {f"em_by_schedule_{t}.png" for t in LAYOUT}
    assert names == set(report["outputs"]) and all((out / n).stat().st_size > 0 for n in names)
    tables = (out / "tables.md").read_text(encoding="utf-8")
    for c in spec["holm_family"] + spec["secondary"]:
        assert c["name"] in tables
    assert "`random` (baseline)" in tables and "not results" in tables and "Task U equivalence" in tables
    # every (declared contrast, case, schedule) is classified exactly once
    classified = [json.loads(l) for l in (out / "failure_examples.jsonl").read_text(encoding="utf-8").splitlines()]
    declared = R.declared_contrasts(spec)
    assert len(classified) == sum(6 * len(c["schedules"]) for _, c in declared)
    for name, counts in report["failure_counts"].items():
        if name != "_sampled":
            assert sum(counts.values()) == 12
    sampled = [e for e in classified if "annotation" in e]
    assert sampled and len(sampled) == report["failure_counts"]["_sampled"]
    assert all(e["category"] != "both_correct" and e["gold"] == {"gold_aliases": ["gold"]} for e in sampled)
    assert all(e["full_cache"]["exact_match"] == 1 and len(e["a_rows"]) in (1, 3) for e in sampled)


def test_classification_uses_seed_majority(setup):
    _, rows, spec, _ = setup
    target = ("synthetic_priority", "synthetic_priority-0", "early_drop")

    def edit(policy_correct_seeds, baseline):
        out = []
        for r in rows:
            r = dict(r)
            if (r["task_id"], r["case_id"], r["schedule_id"]) == target:
                if r.get("checkpoint_id", "").startswith("v3-main-shock-") and r["method_id"] == "rl":
                    r["exact_match"] = int(r["policy_seed"] in policy_correct_seeds)
                elif r["method_id"] == "random":
                    r["exact_match"] = baseline
            out.append(r)
        cats = [e for e in R.classify(out, spec) if e["contrast"].startswith("primary")
                and (e["case_id"], e["schedule"]) == target[1:]]
        assert len(cats) == 1
        return cats[0]["category"]
    assert edit(SEEDS, 0) == "a_only_correct"
    assert edit(SEEDS[:2], 0) == "a_only_correct"
    assert edit(SEEDS[:1], 1) == "b_only_correct"
    assert edit([], 0) == "both_wrong_full_cache_right"
    assert edit(SEEDS, 1) == "both_correct"


def test_report_is_deterministic(setup):
    args, _, _, tmp = setup
    a = R.build(args(output=str(tmp / "a")))
    b = R.build(args(output=str(tmp / "b")))
    for name in ("tables.md", "failure_examples.jsonl", "failure_examples.md"):
        assert a["outputs"][name] == b["outputs"][name]


def test_scopes_never_mix(setup):
    args, rows, _, tmp = setup

    def write(name, rs):
        p = tmp / name
        p.write_text("".join(json.dumps(r) + "\n" for r in rs), encoding="utf-8")
        return [str(p)]
    with pytest.raises(SystemExit, match="non-final rows"):
        R.build(args(scope="final"))
    final = [dict(r, split="final") for r in rows]
    with pytest.raises(SystemExit, match="use --scope final"):
        R.build(args(scored=write("final.jsonl", final)))
    pilots = [dict(r, pilot_substitute=True) if r.get("checkpoint_id") else r for r in final]
    with pytest.raises(SystemExit, match="pilot stand-in"):
        R.build(args(scope="final", scored=write("pilots.jsonl", pilots)))
    report = R.build(args(scope="final", scored=write("final_ok.jsonl", final), output=str(tmp / "final")))
    assert report["scope_note"] is None and "not results" not in (tmp / "final" / "tables.md").read_text(encoding="utf-8")


def test_summary_from_another_spec_is_refused(setup):
    args, _, spec, tmp = setup
    other = tmp / "other_spec.json"
    other.write_text(json.dumps({**spec, "alpha": 0.1}), encoding="utf-8")
    with pytest.raises(SystemExit, match="different analysis spec"):
        R.build(args(spec=str(other)))


def test_summary_must_come_from_the_given_rows(setup):
    """Tables (from the summary) and failure examples (from the rows) must describe one batch."""
    args, rows, _, tmp = setup

    def write(name, rs):
        p = tmp / name
        p.write_text("".join(json.dumps(r) + "\n" for r in rs), encoding="utf-8")
        return [str(p)]
    flipped = [dict(r, exact_match=1 - r["exact_match"]) if i == 40 else r for i, r in enumerate(rows)]
    with pytest.raises(SystemExit, match="not computed from these scored rows"):
        R.build(args(scored=write("flipped.jsonl", flipped)))
    fewer = [r for r in rows if r["case_id"] != "synthetic_code-5"]
    with pytest.raises(SystemExit, match="not computed from these scored rows"):
        R.build(args(scored=write("fewer.jsonl", fewer)))
    final = [dict(r, split="final") for r in flipped]  # a validation summary next to different final rows
    with pytest.raises(SystemExit, match="not computed from these scored rows"):
        R.build(args(scope="final", scored=write("final.jsonl", final)))
    with pytest.raises(SystemExit, match="needs --scored"):
        R.build(args(scope="final", scored=None))


def test_inputs_with_the_same_file_name_are_all_recorded(setup):
    """Per-task labels (and per-shard results) share file names; every input's hash must still be recorded."""
    args, _, _, tmp = setup
    paths = []
    for task in ("synthetic_priority", "synthetic_code"):
        (tmp / task).mkdir()
        target = tmp / task / "labels.jsonl.gz"
        with gzip.open(target, "wt", encoding="utf-8") as f:
            for c in range(6):
                f.write(json.dumps({"case_id": f"{task}-{c}", "prompt_version": f"{task}-pv", "gold_aliases": ["gold"]}) + "\n")
        paths.append(str(target))
    report = R.build(args(labels=paths, output=str(tmp / "two")))
    assert len(report["labels_sha256"]) == 2 and len(set(report["labels_sha256"].values())) == 2


def test_missing_contrast_rows_fail_loudly(setup):
    _, rows, spec, _ = setup
    broken = [r for r in rows if not (r["method_id"] == "random" and r["case_id"] == "synthetic_priority-1"
                                      and r["schedule_id"] == "late_drop")]
    with pytest.raises(SystemExit, match="lacks rows"):
        R.classify(broken, spec)
