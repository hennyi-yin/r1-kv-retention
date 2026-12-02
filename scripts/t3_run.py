"""T3 command-line entry point.

Subcommands
  build      Build versioned validation (and training-pool) cases, labels and manifests.
  evaluate   Run methods x schedules over a case input file (labels are never read).
  score      Join raw results with labels and apply the T3 scorers.
  check      Audit a scored run: completeness, budgets, occupancy, prefix freeze.
  replay     Re-run a subset and require identical retained positions and predictions.
  analyze    Tables, paired bootstrap, scorer comparison and K-norm diagnostics.
  select-prompts  Apply the pre-registered prompt-selection rule to full-cache results.
  freeze     Record the M2 freeze and build the final split (inputs/labels kept out of Git).
  matrix     Export the final evaluation job matrix for T1.
"""

import argparse
import json
import platform
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from t3 import data  # noqa: E402
from t3.common import (ROOT, MODEL_REVISION, PREFIX_TOKENS, append_jsonl, context_hash, dump_json,  # noqa: E402
                       git_state, load_json, load_tokenizer, read_jsonl, source_hashes, tokenizer_identity,
                       write_jsonl, model_identity, obj_hash)
from t3.schedules import TEST_SCHEDULES, check_matched_pair  # noqa: E402

ART = ROOT / "artifacts" / "t3_m2"
SQUAD_PATH = ROOT / "data" / "raw" / data.SQUAD_FILE


def result_key(row):
    return (row["case_id"], row["prompt_version"], row["method_id"], row.get("schedule_id"), row.get("checkpoint_id"))


# ---------------------------------------------------------------- build

def write_split(folder, cases, labels, name, extra=None):
    for c, l in zip(cases, labels):
        data.validate_pair(c, l)
    write_jsonl(folder / "inputs.jsonl.gz", cases)
    write_jsonl(folder / "labels.jsonl.gz", labels)
    man = data.manifest(cases, labels, name, extra)
    dump_json(folder / "manifest.json", man)
    return man


def cmd_build(args):
    tok = load_tokenizer()
    out = Path(args.output)
    report = {"tokenizer": tokenizer_identity(tok), "squad_sha256": data.SQUAD_SHA256, "splits": {}}
    hashes = {}
    for pv in ["syn-v1-qwen3-nonthinking-codecue", "syn-v1-qwen3-nonthinking-plain"]:
        cases, labels = data.synthetic_split(tok, "validation", args.syn_validation, pv)
        man = write_split(out / "validation" / pv, cases, labels, f"syn-v1-validation-{pv}")
        report["splits"][f"validation/{pv}"] = {"cases": man["cases"], "inputs_hash": man["inputs_hash"]}
        hashes.setdefault("validation", set()).update(l["context_hash"] for l in labels)
    articles = data.load_squad(SQUAD_PATH)
    report["squad_article_split"] = data.article_split(articles)
    for pv in ["qa-v1-qwen3-nonthinking-answercue", "qa-v1-qwen3-nonthinking-plain"]:
        cases, labels, rep = data.squad_split(tok, articles, "validation", args.qa_per_article, pv)
        man = write_split(out / "validation" / pv, cases, labels, f"squad11-v1-validation-{pv}", {"construction": rep})
        cb = [data.closed_book_case(tok, l, pv) for l in labels]
        write_jsonl(out / "validation" / data.CLOSED_BOOK_PROMPTS[pv] / "inputs.jsonl.gz", cb)
        cb_labels = [{**l, "prompt_version": data.CLOSED_BOOK_PROMPTS[pv], "context_hash": context_hash(c["prefix_ids"]),
                      "evidence_token_span": None} for c, l in zip(cb, labels)]
        write_jsonl(out / "validation" / data.CLOSED_BOOK_PROMPTS[pv] / "labels.jsonl.gz", cb_labels)
        report["splits"][f"validation/{pv}"] = {"cases": man["cases"], "inputs_hash": man["inputs_hash"],
                                                 "shortfalls": rep["shortfalls"]}
        hashes["validation"].update(l["context_hash"] for l in labels)
    pilot_hashes, pilot_records = data.historical_pilot_hashes(tok)
    syn_labels = read_jsonl(out / "validation" / "syn-v1-qwen3-nonthinking-codecue" / "labels.jsonl.gz")
    report["isolation"] = {
        "validation_vs_pilot_prefix_hash_overlap": len(hashes["validation"] & pilot_hashes),
        "validation_vs_pilot_record_set_overlap": len({l["record_set_hash"] for l in syn_labels} & pilot_records),
        "pilot_seeds_checked": len(pilot_hashes)}
    report["schedules"] = check_matched_pair()
    dump_json(out / "build_report.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "squad_article_split"}, indent=1))


def cmd_build_train(args):
    """Training candidate pool for T2 under the frozen synthetic prompt."""
    tok = load_tokenizer()
    out = Path(args.output) / "train" / args.prompt_version
    cases, labels = data.synthetic_split(tok, "train", args.count, args.prompt_version)
    man = write_split(out, cases, labels, f"syn-v1-train-{args.prompt_version}")
    val = read_jsonl(Path(args.output) / "validation" / args.prompt_version / "labels.jsonl.gz")
    overlap = {l["context_hash"] for l in labels} & {l["context_hash"] for l in val}
    _, pilot_records = data.historical_pilot_hashes(tok)
    report = {"cases": man["cases"], "train_validation_hash_overlap": len(overlap),
              "train_pilot_record_set_overlap": len({l["record_set_hash"] for l in labels} & pilot_records)}
    dump_json(out / "isolation.json", report)
    print(report)


# ---------------------------------------------------------------- evaluate

def cmd_evaluate(args):
    import torch
    from t3.runtime import CONSTRAINED, run_episode
    cases = read_jsonl(args.inputs)
    if any(c["split"] == "final" for c in cases) and not args.allow_final:
        raise SystemExit("Final split is closed until the M2 freeze; pass --allow-final for the frozen matrix")
    if args.case_ids:
        wanted = set(args.case_ids.split(","))
        cases = [c for c in cases if c["case_id"] in wanted]
    if args.limit:
        cases = cases[:args.limit]
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    results_path = out / "results.jsonl"
    done = {result_key(r) for r in read_jsonl(results_path) if r["status"] == "ok"} if results_path.exists() else set()
    tok = load_tokenizer()
    from t3.common import load_model
    model = load_model()
    policy, checkpoint = None, {"checkpoint_id": None, "training_setting": None, "policy_seed": None}
    if args.checkpoint:
        from t3.policy import load_checkpoint
        policy, checkpoint = load_checkpoint(args.checkpoint, "cuda")
    config = {"run_id": args.run_id, "inputs": str(Path(args.inputs).as_posix()),
              "inputs_sha256": "sha256:" + __import__("hashlib").sha256(Path(args.inputs).read_bytes()).hexdigest(),
              "methods": args.methods, "schedules": args.schedules, "checkpoint": checkpoint,
              "git": git_state(), "sources": source_hashes(), "model": model_identity(),
              "tokenizer": tokenizer_identity(tok), "torch": torch.__version__,
              "transformers": __import__("transformers").__version__, "gpu": torch.cuda.get_device_name(),
              "python": platform.python_version(), "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    config_path = out / f"run_config_{args.run_id}.json"
    dump_json(config_path, config)
    jobs = []
    for case in cases:
        for method in args.methods:
            schedules = args.schedules if method in CONSTRAINED else [None]
            for schedule in schedules:
                jobs.append((case, method, schedule))
    print(f"{len(jobs)} jobs, {len(done)} already complete", flush=True)
    for n, (case, method, schedule) in enumerate(jobs):
        key = (case["case_id"], case["prompt_version"], method, schedule, checkpoint["checkpoint_id"])
        if key in done:
            continue
        base = {"run_id": args.run_id, "run_config_id": config_path.name, "checkpoint_id": checkpoint["checkpoint_id"],
                "training_setting": checkpoint["training_setting"], "policy_seed": checkpoint["policy_seed"],
                "code_commit": config["git"]["commit"], "model_revision": MODEL_REVISION,
                "case_manifest_id": Path(args.inputs).parent.name}
        try:
            row = run_episode(model, tok, case, schedule or "unconstrained", method, policy,
                              record_candidates=args.record_candidates)
            if method in ("full_cache", "closed_book"):
                row["schedule_id"] = None
            row.update(base)
        except Exception as error:  # infrastructure failure: recorded, stays missing until retried
            row = {**base, "case_id": case["case_id"], "task_id": case["task_id"], "split": case["split"],
                   "prompt_version": case["prompt_version"], "schedule_id": schedule, "method_id": method,
                   "status": "error", "error": f"{type(error).__name__}: {error}",
                   "traceback": traceback.format_exc(limit=4)}
        append_jsonl(results_path, row)
        if n % args.log_every == 0 or row["status"] != "ok":
            print(json.dumps({k: row.get(k) for k in ["case_id", "method_id", "schedule_id", "status", "prediction_raw",
                                                       "resident_tokens_at_query"]} |
                             {"ms": round(row.get("timings_ms", {}).get("total", 0))}), flush=True)


# ---------------------------------------------------------------- score

def cmd_score(args):
    from t3.scoring import score
    labels = {}
    for path in args.labels:
        for l in read_jsonl(path):
            labels[(l["case_id"], l["prompt_version"])] = l
    rows = [r for path in args.results for r in read_jsonl(path)]
    scored, missing = [], 0
    for r in rows:
        if r["status"] != "ok":
            scored.append(r)
            continue
        label = labels.get((r["case_id"], r["prompt_version"]))
        if label is None or label["split"] != r["split"] or label["task_id"] != r["task_id"]:
            missing += 1
            continue
        if label["context_hash"] != r["context_hash"]:
            raise SystemExit(f"Context hash mismatch for {r['case_id']}")
        s = score(r["task_id"], r["prediction_raw"], label["gold_aliases"])
        ev = label.get("evidence_token_span")
        retained = None
        if ev:
            kept = set(r["prefix_kept_positions"])
            retained = all(p in kept for p in range(ev[0], ev[1]))
        scored.append({**r, **s, "evidence_retained": retained, "position_stratum": label.get("position_stratum"),
                       "article_id": label.get("article_id"), "passage_placement": label.get("passage_placement"),
                       "evidence_in_protected_tail": label.get("evidence_in_protected_tail")})
    write_jsonl(args.output, scored)
    print({"rows": len(rows), "scored": len(scored), "unlabeled": missing})


# ---------------------------------------------------------------- check / replay / analyze / freeze / matrix

def cmd_check(args):
    from t3.analysis import audit
    jobs = slots = None
    if args.matrix:
        from t3.common import obj_hash
        meta = load_json(args.matrix)
        jobs = read_jsonl(Path(args.matrix).with_suffix(".jobs.jsonl.gz"))
        if obj_hash(jobs) != meta["matrix_hash"]:
            raise SystemExit("Job list does not match the matrix hash")
        if any(j["method_id"] == "rl" for j in jobs):
            if not args.checkpoint_index:
                raise SystemExit("--matrix with RL jobs needs --checkpoint-index")
            from t3.matrix_run import resolve_checkpoints
            decisions = load_json(ART / "freeze.json")["decisions"]
            slots, _ = resolve_checkpoints(args.checkpoint_index, args.checkpoint_base
                                           or Path(args.checkpoint_index).parent, decisions)
    report = audit(read_jsonl(args.scored), args.expect_methods, args.expect_schedules,
                   [c for path in args.inputs for c in read_jsonl(path)] if args.inputs else None, jobs, slots)
    if args.matrix:
        report["matrix"] = {"path": args.matrix, "matrix_hash": meta["matrix_hash"], "jobs": len(jobs)}
    dump_json(args.output, report)
    print(json.dumps({k: v for k, v in report.items() if not isinstance(v, (list, dict)) or k == "failures"}, indent=1))
    if not report["pass"]:
        raise SystemExit(1)


def cmd_replay(args):
    from t3.common import load_model
    from t3.runtime import run_episode
    tok = load_tokenizer()
    model = load_model()
    cases = {c["case_id"]: c for c in read_jsonl(args.inputs)}
    previous = [r for r in read_jsonl(args.results) if r["status"] == "ok" and r["method_id"] in args.methods
                and (r["schedule_id"] in args.schedules or r["schedule_id"] is None)]
    previous = [r for r in previous if r["case_id"] in set(list(cases)[:args.cases])]
    checks = []
    for r in previous:
        new = run_episode(model, tok, cases[r["case_id"]], r["schedule_id"] or "unconstrained", r["method_id"])
        checks.append({"case_id": r["case_id"], "method_id": r["method_id"], "schedule_id": r["schedule_id"],
                       "same_kept_positions": new["prefix_kept_positions"] == r["prefix_kept_positions"],
                       "same_generated_ids": new["generated_token_ids"] == r["generated_token_ids"],
                       "same_eviction_sequence": [s["block_id"] for e in new["eviction_events"] for s in e["steps"]]
                       == [s["block_id"] for e in r["eviction_events"] for s in e["steps"]],
                       "same_random_case_seed": new["random_case_seed"] == r["random_case_seed"]})
    report = {"checks": checks, "replayed": len(checks),
              "pass": bool(checks) and all(all(v for k, v in c.items() if k.startswith("same_")) for c in checks)}
    dump_json(args.output, report)
    print({k: v for k, v in report.items() if k != "checks"})
    if not report["pass"]:
        raise SystemExit(1)


def cmd_analyze(args):
    from t3.analysis import analyze
    analyze(args)


def cmd_select_prompts(args):
    """Apply the pre-registered rule (artifacts/t3_m2/m2_plan.json, stage 1) to full-cache results."""
    rows = [r for r in read_jsonl(args.scored) if r["status"] == "ok" and r["method_id"] == "full_cache"]
    plan = load_json(ART / "m2_plan.json")
    gates = {"synthetic_code": 0.80, "squad_qa": 0.60}
    cue = {"synthetic_code": "syn-v1-qwen3-nonthinking-codecue", "squad_qa": "qa-v1-qwen3-nonthinking-answercue"}
    out = {"rule": plan["stage_1_prompt_selection"]["rule"], "tasks": {}}
    for task in ("synthetic_code", "squad_qa"):
        stats = {}
        for pv in sorted({r["prompt_version"] for r in rows if r["task_id"] == task}):
            v = [r for r in rows if r["prompt_version"] == pv]
            stats[pv] = {"n": len(v), "exact_match": sum(r["exact_match"] for r in v) / len(v),
                         "format_ok": sum(bool(r["format_ok"]) for r in v) / len(v)}
        best = max(stats, key=lambda pv: (stats[pv]["exact_match"], stats[pv]["format_ok"], pv == cue[task]))
        out["tasks"][task] = {"variants": stats, "selected": best, "answerability_gate": gates[task],
                              "gate_pass": stats[best]["exact_match"] >= gates[task]}
    dump_json(args.output, out)
    print(json.dumps(out, indent=1))


def cmd_freeze(args):
    from t3.freeze import freeze
    freeze(args)


def cmd_matrix(args):
    from t3.freeze import export_matrix
    if args.split == "validation" and Path(args.output).resolve() == (ART / "t1_job_matrix.json").resolve():
        raise SystemExit("Write the validation smoke matrix somewhere other than the final job matrix")
    export_matrix(args)


def cmd_materialize(args):
    from t3.freeze import materialize
    materialize(args)


def cmd_run_matrix(args):
    from t3.matrix_run import run_matrix
    run_matrix(args)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--output", default=str(ART / "data"))
    b.add_argument("--syn-validation", type=int, default=24)
    b.add_argument("--qa-per-article", type=int, default=2)
    bt = sub.add_parser("build-train")
    bt.add_argument("--output", default=str(ART / "data"))
    bt.add_argument("--count", type=int, default=256)
    bt.add_argument("--prompt-version", required=True)
    e = sub.add_parser("evaluate")
    e.add_argument("--inputs", required=True)
    e.add_argument("--output", required=True)
    e.add_argument("--run-id", required=True)
    e.add_argument("--methods", nargs="+", required=True)
    e.add_argument("--schedules", nargs="+", default=TEST_SCHEDULES)
    e.add_argument("--checkpoint")
    e.add_argument("--case-ids")
    e.add_argument("--limit", type=int)
    e.add_argument("--record-candidates", action="store_true")
    e.add_argument("--allow-final", action="store_true")
    e.add_argument("--log-every", type=int, default=10)
    s = sub.add_parser("score")
    s.add_argument("--results", nargs="+", required=True)
    s.add_argument("--labels", nargs="+", required=True)
    s.add_argument("--output", required=True)
    c = sub.add_parser("check")
    c.add_argument("--scored", required=True)
    c.add_argument("--inputs", nargs="+")
    c.add_argument("--expect-methods", nargs="+", required=True)
    c.add_argument("--expect-schedules", nargs="+", default=TEST_SCHEDULES)
    c.add_argument("--output", required=True)
    c.add_argument("--matrix", help="Exported job matrix; expected keys become exactly its jobs")
    c.add_argument("--checkpoint-index", help="T2 checkpoint index that fills the matrix's RL slots")
    c.add_argument("--checkpoint-base", help="Directory the index's checkpoint paths are relative to")
    r = sub.add_parser("replay")
    r.add_argument("--inputs", required=True)
    r.add_argument("--results", required=True)
    r.add_argument("--methods", nargs="+", default=["random", "k_norm"])
    r.add_argument("--schedules", nargs="+", default=["early_drop", "late_drop"])
    r.add_argument("--cases", type=int, default=6)
    r.add_argument("--output", required=True)
    a = sub.add_parser("analyze")
    a.add_argument("--scored", nargs="+", required=True)
    a.add_argument("--output", required=True)
    a.add_argument("--bootstrap", type=int, default=10000)
    a.add_argument("--rng-seed", type=int, default=20261124)
    sp = sub.add_parser("select-prompts")
    sp.add_argument("--scored", required=True)
    sp.add_argument("--output", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--decisions", required=True)
    f.add_argument("--output", default=str(ART))
    m = sub.add_parser("matrix")
    m.add_argument("--freeze", required=True)
    m.add_argument("--output", required=True)
    m.add_argument("--split", choices=["final", "validation"], default="final",
                   help="validation builds a smoke matrix with the same layout on already-used validation cases")
    m.add_argument("--cases-per-set", type=int, help="validation smoke only: first N cases of each set")
    mf = sub.add_parser("materialize-final", help="Rebuild data/t3_final and verify it against the freeze record")
    mf.add_argument("--freeze", default=str(ART / "freeze.json"))
    rm = sub.add_parser("run-matrix", help="Run an exported job matrix with the T3 runtime (resumable)")
    rm.add_argument("--matrix", required=True)
    rm.add_argument("--checkpoint-index")
    rm.add_argument("--checkpoint-base", help="Directory the index's checkpoint paths are relative to (default: its folder)")
    rm.add_argument("--precision", choices=["bf16","fp16"], default="bf16", help="Must match native T2 checkpoint precision")
    rm.add_argument("--output", required=True)
    rm.add_argument("--run-id")
    rm.add_argument("--shard", help="i/n: run every n-th job starting at i, for parallel GPUs (separate --output each)")
    rm.add_argument("--limit", type=int)
    rm.add_argument("--allow-final", action="store_true")
    rm.add_argument("--allow-dirty", action="store_true")
    rm.add_argument("--verify-only", action="store_true",
                    help="Run every pre-flight check (matrix, inputs, checkpoints, seeds) and exit without running episodes")
    rm.add_argument("--log-every", type=int, default=50)
    args = ap.parse_args()
    {"build": cmd_build, "build-train": cmd_build_train, "evaluate": cmd_evaluate, "score": cmd_score,
     "check": cmd_check, "replay": cmd_replay, "analyze": cmd_analyze, "freeze": cmd_freeze,
     "select-prompts": cmd_select_prompts,
     "matrix": cmd_matrix, "materialize-final": cmd_materialize, "run-matrix": cmd_run_matrix}[args.cmd](args)


if __name__ == "__main__":
    main()
