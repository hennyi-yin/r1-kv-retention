"""T3 data and evaluation hand-off for Task P (priority records, ``t2v3.tasks``).

Subcommands, in the order they are used:

  build              Write the train/validation Task P sets and their manifests (artifacts/t3_taskp/data).
  fit-prior          Fit the position_prior baseline on the train labels (artifacts/t3_taskp/position_prior.json).
  baselines          Real Qwen run of all non-learned baselines, including position_prior and the privileged
                     oracle, on the validation cases with the T3 runtime. Validation only.
  calibrate          Real Qwen run on the 24 validation cases: full-cache answerability gate (EM >= 0.90) and
                     calibration of the proxy rewards against generated strict EM. Validation only.
  freeze             After a passing calibration: generate the final split once into data/t3_final (ignored by
                     Git) and record only its manifest (case IDs and hashes) and the isolation checks.
  materialize-final  Rebuild data/t3_final from the freeze record and verify it hash for hash.
  matrix             Export the Task P final job matrix from the freeze record.

Every pair is checked with ``t2v3.tasks.validate_pair(..., tok=tok)``, which also replays it from its seed.
The Task P sets are independent of the Task U (T3 M2) sets, whose freeze is unchanged.
"""
import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from t3.common import (MODEL_REVISION, ROOT, dump_json, git_state, load_json, load_tokenizer, obj_hash,  # noqa: E402
                       read_jsonl, sha256_file, tokenizer_identity, write_jsonl)
from t3.data import manifest  # noqa: E402
from t3.runtime import case_random_seed  # noqa: E402
from t2v3 import tasks  # noqa: E402

ART = ROOT / "artifacts" / "t3_taskp"
FINAL_DIR = ROOT / "data" / "t3_final"
DECISIONS = ART / "decisions.json"
CALIBRATION = ART / "evidence" / "calibration.json"
CALIBRATION_SCHEDULES = ["fixed_448", "early_drop", "late_drop"]
CALIBRATION_METHODS = ["sink_recent", "k_norm", "random"]
PRIOR = ART / "position_prior.json"
BASELINES = ART / "evidence" / "baselines_validation.json"
BASELINE_METHODS = ["sink_recent", "k_norm", "random", "position_prior", "oracle"]
FULL_CACHE_GATE = 0.90


def sources():
    files = [ROOT / "scripts" / "t2v3" / "tasks.py", ROOT / "scripts" / "t2v3" / "task_adapter.py",
             ROOT / "scripts" / "t3_taskp.py", ROOT / "scripts" / "t3" / "data.py", ROOT / "scripts" / "t3" / "common.py",
             ROOT / "scripts" / "t3" / "baselines.py", ROOT / "scripts" / "t3" / "runtime.py", ROOT / "scripts" / "t2" / "eviction.py"]
    return {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in files}


def generate(tok, split, count, decisions):
    cue = decisions["prompt_version"] == tasks.prompt_version_of(True, decisions["markers"])
    pairs = [tasks.synthetic_priority(tok, split, i, cue=cue, markers=decisions["markers"]) for i in range(count)]
    if any(c["prompt_version"] != decisions["prompt_version"] for c, _ in pairs):
        raise SystemExit("Generated prompt version differs from the declared one")
    for c, l in pairs:
        tasks.validate_pair(c, l, allow_final=split == "final", tok=tok)
    hashes = [l["context_hash"] for _, l in pairs]
    if len(set(hashes)) != len(hashes):
        raise SystemExit(f"Duplicate Task P context in {split}")
    return [c for c, _ in pairs], [l for _, l in pairs]


def set_dir(split, pv):
    return ART / "data" / split / pv


def strata(labels):
    return {"position_stratum": dict(sorted(Counter(l["position_stratum"] for l in labels).items())),
            "evidence_in_protected_tail": sum(l["evidence_in_protected_tail"] for l in labels)}


def cmd_build(args):
    d = load_json(args.decisions)
    tok = load_tokenizer()
    out = {}
    for split, count in [("train", d["train_cases"]), ("validation", d["validation_cases"])]:
        cases, labels = generate(tok, split, count, d)
        folder = set_dir(split, d["prompt_version"])
        write_jsonl(folder / "inputs.jsonl.gz", cases)
        write_jsonl(folder / "labels.jsonl.gz", labels)
        man = manifest(cases, labels, f"{split}-{d['prompt_version']}",
                       {"split": split, "strata": strata(labels), "tokenizer": tokenizer_identity(tok), "sources": sources()})
        dump_json(folder / "manifest.json", man)
        out[split] = {k: man[k] for k in ("cases", "inputs_hash", "labels_hash")} | {"strata": man["strata"]}
    train = set(load_json(set_dir("train", d["prompt_version"]) / "manifest.json")["context_hashes"].values())
    val = set(load_json(set_dir("validation", d["prompt_version"]) / "manifest.json")["context_hashes"].values())
    if train & val:
        raise SystemExit("Train and validation share a context")
    # The T2 v3 trainer builds its bank with t2v3.task_adapter.make_case; it must see exactly these cases.
    from t2v3.task_adapter import make_case
    for split in ["train", "validation"]:
        cases = read_jsonl(set_dir(split, d["prompt_version"]) / "inputs.jsonl.gz")
        if any(make_case(tok, "synthetic_priority", split, i)[0] != c for i, c in enumerate(cases)):
            raise SystemExit(f"T2 make_case disagrees with the {split} set")
    print(json.dumps(out, indent=1))


def cmd_fit_prior(args):
    from t3.baselines import fit_position_prior
    d = load_json(args.decisions)
    folder = set_dir("train", d["prompt_version"])
    prior = fit_position_prior(read_jsonl(folder / "labels.jsonl.gz"))
    prior["train_labels_hash"] = load_json(folder / "manifest.json")["labels_hash"]
    dump_json(args.output, prior)
    top = sorted(range(len(prior["scores"])), key=lambda b: -prior["scores"][b])[:8]
    print(json.dumps({"train_cases": prior["train_cases"], "scores_hash": prior["scores_hash"],
                      "highest_blocks": top, "zero_blocks": [b for b, x in enumerate(prior["scores"]) if x == 0]}))


def cmd_baselines(args):
    import torch
    from t3.baselines import block_scores
    from t3.common import load_model
    from t3.runtime import run_episode
    from t3.schedules import TEST_SCHEDULES
    d = load_json(args.decisions)
    prior = load_json(args.prior)
    pv = d["prompt_version"]
    if prior["train_labels_hash"] != load_json(set_dir("train", pv) / "manifest.json")["labels_hash"]:
        raise SystemExit("Position prior was fitted on different train labels")
    cases = read_jsonl(set_dir("validation", pv) / "inputs.jsonl.gz")
    labels = {l["case_id"]: l for l in read_jsonl(set_dir("validation", pv) / "labels.jsonl.gz")}
    tok = load_tokenizer()
    model = load_model(precision="bf16")
    rows = []
    jobs = [("full_cache", None)] + [(m, s) for s in TEST_SCHEDULES for m in BASELINE_METHODS]
    for case in cases:
        label = labels[case["case_id"]]
        tasks.validate_pair(case, label, tok=tok)
        for method, schedule in jobs:
            with torch.no_grad():
                row = run_episode(model, tok, case, schedule, method, block_scores=block_scores(method, label, prior))
            kept = set(row["prefix_kept_positions"])
            s, e = label["evidence_token_span"]
            rows.append({"case_id": case["case_id"], "method": method, "schedule": schedule,
                         "position_stratum": label["position_stratum"], "prediction": row["prediction_raw"],
                         "em": tasks.score(row["prediction_raw"], label["gold_aliases"]),
                         "evidence_kept": all(p in kept for p in range(s, e)),
                         "active_codes_kept": tasks.askable_retained(label, kept),
                         "resident_tokens_at_query": row["resident_tokens_at_query"],
                         "nominal_prefix_budget": row["nominal_prefix_budget"],
                         "block_scores_hash": row["block_scores_hash"],
                         "privileged_labels_used": row["privileged_labels_used"]})
            print(json.dumps(rows[-1]), flush=True)
    cells = defaultdict(list)
    for r in rows:
        cells[(r["method"], r["schedule"])].append(r)
    table = {f"{m}|{s}": {"em": sum(r["em"] for r in v) / len(v),
                          "evidence_kept": sum(r["evidence_kept"] for r in v) / len(v),
                          "active_codes_kept": sum(r["active_codes_kept"] for r in v) / len(v),
                          "nominal_prefix_budget": sorted({r["nominal_prefix_budget"] for r in v})}
             for (m, s), v in sorted(cells.items(), key=lambda kv: (kv[0][0], kv[0][1] or ""))}
    by_method = {m: sum(r["em"] for r in rows if r["method"] == m) / sum(r["method"] == m for r in rows)
                 for m in ["full_cache"] + BASELINE_METHODS}
    budgets = defaultdict(set)
    for r in rows:
        if r["schedule"]:
            budgets[r["schedule"]].add(r["nominal_prefix_budget"])
    record = {"schema": "t3-taskp-baselines-v1", "split": "validation", "prompt_version": pv, "cases": len(cases),
              "runtime": "t3.runtime.run_episode, question in one forward pass", "precision": "bf16",
              "device": torch.cuda.get_device_name(), "model_revision": MODEL_REVISION,
              "position_prior": {k: prior[k] for k in ("version", "scores_hash", "train_cases", "train_labels_hash")},
              "note": "Validation only. oracle reads the case's labels and is a privileged reference, not a constrained baseline.",
              "summary": {"em_by_method": by_method, "equal_budget_per_schedule": all(len(b) == 1 for b in budgets.values()),
                          "em_by_method_schedule": table},
              "git": git_state(), "sources": sources(), "rows": rows}
    dump_json(args.output, record)
    print(json.dumps(record["summary"]["em_by_method"], indent=1), json.dumps(record["summary"]["equal_budget_per_schedule"]))


# ---------------------------------------------------------------- calibration (validation only)

def pearson(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx, syy = sum((x - mx) ** 2 for x in xs), sum((y - my) ** 2 for y in ys)
    return sxy / (sxx * syy) ** 0.5 if sxx > 0 and syy > 0 else None


def cmd_calibrate(args):
    import torch
    from t3.common import load_model
    from t2v3.runtime import run
    d = load_json(args.decisions)
    pv = d["prompt_version"]
    cases = read_jsonl(set_dir("validation", pv) / "inputs.jsonl.gz")
    labels = {l["case_id"]: l for l in read_jsonl(set_dir("validation", pv) / "labels.jsonl.gz")}
    tok = load_tokenizer()
    model = load_model(precision="bf16")
    rows = []
    jobs = [("full_cache", None)] + [(m, s) for s in CALIBRATION_SCHEDULES for m in CALIBRATION_METHODS]
    for case in cases:
        label = labels[case["case_id"]]
        tasks.validate_pair(case, label, tok=tok)
        for method, schedule in jobs:
            with torch.no_grad():
                row, _, _ = run(model, tok, case, schedule or "fixed_448", method, generate=True)
            if row.get("generation_skipped") or row["prediction_raw"] is None:
                raise SystemExit("Calibration needs generated answers")
            kept = row["prefix_kept_positions"]
            s, e = label["evidence_token_span"]
            rows.append({"case_id": case["case_id"], "method": method, "schedule": schedule,
                         "position_stratum": label["position_stratum"],
                         "prediction": row["prediction_raw"], "em": tasks.score(row["prediction_raw"], label["gold_aliases"]),
                         "evidence_kept": all(p in set(kept) for p in range(s, e)),
                         "proxy_equal": tasks.askable_retained(label, kept),
                         "proxy_stratum_weighted": tasks.askable_retained(label, kept, weighted=True)})
            print(json.dumps(rows[-1]), flush=True)
    full = [r for r in rows if r["method"] == "full_cache"]
    constrained = [r for r in rows if r["method"] != "full_cache"]
    em = [r["em"] for r in constrained]
    kept = [r for r in constrained if r["evidence_kept"]]
    lost = [r for r in constrained if not r["evidence_kept"]]
    by = defaultdict(list)
    for r in constrained:
        by[f"{r['method']}|{r['schedule']}"].append(r)
    full_em = sum(r["em"] for r in full) / len(full)
    summary = {
        "full_cache_em": full_em, "full_cache_gate": FULL_CACHE_GATE, "pass": full_em >= FULL_CACHE_GATE,
        "full_cache_em_by_stratum": {k: sum(r["em"] for r in full if r["position_stratum"] == k) / max(1, sum(r["position_stratum"] == k for r in full))
                                     for k in tasks.STRATA},
        "constrained_rows": len(constrained),
        "em_by_method_schedule": {k: {"em": sum(r["em"] for r in v) / len(v),
                                      "proxy_equal": sum(r["proxy_equal"] for r in v) / len(v),
                                      "proxy_stratum_weighted": sum(r["proxy_stratum_weighted"] for r in v) / len(v)}
                                  for k, v in sorted(by.items())},
        "pearson_em_vs_proxy_equal": pearson([r["proxy_equal"] for r in constrained], em),
        "pearson_em_vs_proxy_stratum_weighted": pearson([r["proxy_stratum_weighted"] for r in constrained], em),
        "pearson_em_vs_evidence_kept": pearson([float(r["evidence_kept"]) for r in constrained], em),
        "em_given_evidence_kept": sum(r["em"] for r in kept) / len(kept) if kept else None,
        "em_given_evidence_lost": sum(r["em"] for r in lost) / len(lost) if lost else None,
        "rows_em_equals_evidence_kept": sum(r["em"] == float(r["evidence_kept"]) for r in constrained),
    }
    record = {"schema": "t3-taskp-calibration-v1", "split": "validation", "prompt_version": pv,
              "cases": len(cases), "runtime": "t2v3.runtime.run (T2 v3 training/evaluation runtime), generate=True",
              "precision": "bf16", "device": torch.cuda.get_device_name(), "model_revision": MODEL_REVISION,
              "schedules": CALIBRATION_SCHEDULES, "methods": CALIBRATION_METHODS,
              "note": ("Pearson correlations are descriptive: rows repeat cases across methods and schedules, so "
                       "they are not independent observations. Validation only; final cases are never read."),
              "summary": summary, "git": git_state(), "sources": sources(), "rows": rows}
    dump_json(args.output, record)
    print(json.dumps(summary, indent=1))
    if not summary["pass"]:
        raise SystemExit(f"Full-cache EM {full_em:.3f} is below the {FULL_CACHE_GATE} gate")


# ---------------------------------------------------------------- freeze, materialize, matrix

def final_hashes_elsewhere():
    """Context hashes of every non-final set: Task P train/validation and all T3 M2 (Task U, QA) sets."""
    found = set()
    for p in list((ART / "data").glob("*/*/labels.jsonl.gz")) + list((ROOT / "artifacts" / "t3_m2" / "data").glob("*/*/labels.jsonl.gz")):
        found |= {l["context_hash"] for l in read_jsonl(p)}
    for p in (ROOT / "artifacts" / "t3_m2" / "final_manifest").glob("*.json"):
        found |= set(load_json(p)["context_hashes"].values())
    return found


def build_final(d, tok):
    cases, labels = generate(tok, "final", d["final_cases"], d)
    hashes = {l["context_hash"] for l in labels}
    isolation = {"final_vs_other_sets_hash_overlap": len(hashes & final_hashes_elsewhere()),
                 "final_hashes_unique": len(hashes) == len(labels)}
    if isolation["final_vs_other_sets_hash_overlap"] or not isolation["final_hashes_unique"]:
        raise SystemExit(f"Isolation failed: {isolation}")
    return cases, labels, isolation


def cmd_freeze(args):
    d = load_json(args.decisions)
    out = Path(args.output)
    if (out / "freeze.json").exists():
        raise SystemExit("A Task P freeze already exists; never regenerate the final split")
    cal = load_json(args.calibration)
    if not cal["summary"]["pass"] or cal["prompt_version"] != d["prompt_version"] or cal["precision"] != "bf16":
        raise SystemExit("A passing BF16 calibration for the declared prompt version is required before the freeze")
    if cal["sources"]["scripts/t2v3/tasks.py"] != sources()["scripts/t2v3/tasks.py"]:
        raise SystemExit("The generator changed after calibration; recalibrate first")
    prior = load_json(ROOT / d["position_prior_file"])
    from t3.baselines import block_scores
    block_scores("position_prior", None, prior)  # checks version and hash
    if prior["train_labels_hash"] != load_json(set_dir("train", d["prompt_version"]) / "manifest.json")["labels_hash"]:
        raise SystemExit("The position prior must be fitted on the committed train labels")
    git = git_state()
    if git.get("dirty_tracked_sources") and not args.allow_dirty:
        raise SystemExit("Commit the sources before freezing")
    tok = load_tokenizer()
    cases, labels, isolation = build_final(d, tok)
    folder = Path(args.final_dir) / d["prompt_version"]
    write_jsonl(folder / "inputs.jsonl.gz", cases)
    write_jsonl(folder / "labels.jsonl.gz", labels)
    man = manifest(cases, labels, f"final-{d['prompt_version']}", {"local_path": f"data/t3_final/{d['prompt_version']}"})
    dump_json(out / "final_manifest.json", man)
    record = {"freeze_id": "t3-taskp-freeze-v1", "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "decisions": d,
              "model_revision": MODEL_REVISION, "tokenizer": tokenizer_identity(tok),
              "calibration_sha256": sha256_file(args.calibration),
              "position_prior": {k: prior[k] for k in ("version", "scores_hash", "train_labels_hash")},
              "final_manifest": {k: man[k] for k in ("manifest_id", "inputs_hash", "labels_hash", "cases")},
              "final_strata": strata(labels), "isolation": isolation, "git": git, "sources": sources(),
              "final_results_viewed": False}
    dump_json(out / "freeze.json", record)
    print(json.dumps({k: record[k] for k in ("final_manifest", "final_strata", "isolation")}, indent=1))


def cmd_materialize(args):
    fr = load_json(args.freeze)
    tok = load_tokenizer()
    if tokenizer_identity(tok) != fr["tokenizer"]:
        raise SystemExit("Tokenizer differs from the frozen one")
    cases, labels, _ = build_final(fr["decisions"], tok)
    man = manifest(cases, labels, f"final-{fr['decisions']['prompt_version']}")
    local = load_json(Path(args.freeze).parent / "final_manifest.json")
    checks = {"inputs": man["inputs_hash"] == fr["final_manifest"]["inputs_hash"] == local["inputs_hash"],
              "labels": man["labels_hash"] == fr["final_manifest"]["labels_hash"] == local["labels_hash"],
              "case_ids": man["case_ids"] == local["case_ids"], "context_hashes": man["context_hashes"] == local["context_hashes"]}
    if not all(checks.values()):
        raise SystemExit(f"Rebuild does not reproduce the frozen Task P final split: {checks}")
    folder = Path(args.final_dir) / fr["decisions"]["prompt_version"]
    write_jsonl(folder / "inputs.jsonl.gz", cases)
    write_jsonl(folder / "labels.jsonl.gz", labels)
    print(json.dumps({"freeze_id": fr["freeze_id"], "verified": checks}, indent=1))


def matrix_jobs(d, case_ids):
    pv, slots = d["prompt_version"], d["checkpoint_slots"]
    jobs = []
    for cid in case_ids:
        jobs.append({"case_id": cid, "prompt_version": pv, "method_id": "full_cache", "schedule_id": None,
                     "checkpoint": None, "random_case_seed": None})
        for s in d["schedules"]:
            for m in d["constrained_methods"]:
                if m in slots:  # one job per declared checkpoint slot (untrained = initial policies; rl = trained)
                    for group, n in slots[m].items():
                        for k in range(n):
                            jobs.append({"case_id": cid, "prompt_version": pv, "method_id": m, "schedule_id": s,
                                         "checkpoint": f"<T2 v3 {group} index entry {k + 1}/{n}>", "random_case_seed": None})
                else:
                    jobs.append({"case_id": cid, "prompt_version": pv, "method_id": m, "schedule_id": s, "checkpoint": None,
                                 "random_case_seed": case_random_seed(cid) if m == "random" else None})
    return jobs


def cmd_matrix(args):
    fr = load_json(args.freeze)
    d = fr["decisions"]
    case_ids = load_json(Path(args.freeze).parent / "final_manifest.json")["case_ids"]
    jobs = matrix_jobs(d, case_ids)
    by = Counter(j["method_id"] for j in jobs)
    out = {"freeze_id": fr["freeze_id"], "task_id": tasks.TASK_ID, "split": "final", "jobs": len(jobs),
           "inputs": f"data/t3_final/{d['prompt_version']}/inputs.jsonl.gz", "jobs_by_method": dict(sorted(by.items())),
           "join_key": ["case_id", "prompt_version", "method_id", "schedule_id", "checkpoint_id"],
           "rules": ["Run every job in CUDA BF16 at the pinned model revision; infrastructure failures are retried, never dropped.",
                     "Rebuild the inputs with `scripts/t3_taskp.py materialize-final` first; it refuses any hash difference.",
                     "Checkpoint slots map, in index order, to the passing T2 v3 handoff index of the named stage "
                     "(main: 9 Task P runs; ablation: 3 no-content-feature runs; control: 3 Task U runs). Untrained "
                     "slots are the initial policies of the three main policy seeds.",
                     "position_prior and oracle run with t3.runtime block_scores from t3.baselines: position_prior uses the "
                     "frozen prior (hash in the freeze record), oracle the case's own labels (privileged; reported apart from "
                     "the constrained-baseline ranking).",
                     "Random jobs carry random_case_seed (t3.runtime.case_random_seed); the block sampler uses exactly that value.",
                     "Score with the strict four-digit scorer (t2v3.tasks.score). Labels stay in data/t3_final and are "
                     "joined only after every job has run."],
           "matrix_hash": obj_hash(jobs)}
    dump_json(args.output, out)
    write_jsonl(Path(args.output).with_suffix(".jobs.jsonl.gz"), jobs)
    print(json.dumps({k: v for k, v in out.items() if k != "rules"}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--decisions", default=str(DECISIONS))
    fp = sub.add_parser("fit-prior")
    fp.add_argument("--decisions", default=str(DECISIONS))
    fp.add_argument("--output", default=str(PRIOR))
    bl = sub.add_parser("baselines")
    bl.add_argument("--decisions", default=str(DECISIONS))
    bl.add_argument("--prior", default=str(PRIOR))
    bl.add_argument("--output", default=str(BASELINES))
    c = sub.add_parser("calibrate")
    c.add_argument("--decisions", default=str(DECISIONS))
    c.add_argument("--output", default=str(CALIBRATION))
    f = sub.add_parser("freeze")
    f.add_argument("--decisions", default=str(DECISIONS))
    f.add_argument("--calibration", default=str(CALIBRATION))
    f.add_argument("--output", default=str(ART))
    f.add_argument("--final-dir", default=str(FINAL_DIR))
    f.add_argument("--allow-dirty", action="store_true", help="Dry runs only; a real freeze needs committed sources")
    m = sub.add_parser("materialize-final")
    m.add_argument("--freeze", default=str(ART / "freeze.json"))
    m.add_argument("--final-dir", default=str(FINAL_DIR))
    x = sub.add_parser("matrix")
    x.add_argument("--freeze", default=str(ART / "freeze.json"))
    x.add_argument("--output", default=str(ART / "taskp_job_matrix.json"))
    args = ap.parse_args()
    {"build": cmd_build, "fit-prior": cmd_fit_prior, "baselines": cmd_baselines, "calibrate": cmd_calibrate, "freeze": cmd_freeze,
     "materialize-final": cmd_materialize, "matrix": cmd_matrix}[args.cmd](args)


if __name__ == "__main__":
    main()
