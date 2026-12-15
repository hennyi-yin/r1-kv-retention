"""Exploratory validation of the instruction-as-query keep rule on the 24 Task P validation cases.

Runs, on one GPU, full cache plus every constrained non-learned method on the five T3 test schedules:
``instruction_query`` (t3.instruction_query), ``sink_recent``, ``k_norm``, ``random``, ``position_prior`` and the
privileged ``oracle``. 24 x (1 + 6 x 5) = 744 episodes. Validation only: it never touches the frozen final
split, the declared statistics or any checkpoint. Rows are appended as they finish, so a rerun resumes.

    python scripts/t3_instruction_query_val.py --output results/instruction_query_val
"""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from t3.common import MODEL_REVISION, append_jsonl, dump_json, git_state, load_json, load_tokenizer, read_jsonl  # noqa: E402
from t2v3 import tasks  # noqa: E402

ART = Path(__file__).resolve().parents[1] / "artifacts" / "t3_taskp"
METHODS = ["instruction_query", "sink_recent", "k_norm", "random", "position_prior", "oracle"]


def summarize(rows):
    cells = defaultdict(list)
    for r in rows:
        cells[(r["method"], r["schedule"])].append(r)
        if r["schedule"]:
            cells[(r["method"], "all")].append(r)
    table = {}
    for (m, s), v in sorted(cells.items(), key=lambda kv: (kv[0][0], kv[0][1] or "")):
        table[f"{m}|{s}"] = {"n": len(v), "em": sum(r["em"] for r in v) / len(v),
                             "evidence_kept": sum(r["evidence_kept"] for r in v) / len(v),
                             "active_codes_kept": sum(r["active_codes_kept"] for r in v) / len(v)}
    return table


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", required=True)
    ap.add_argument("--methods", nargs="+", default=METHODS)
    ap.add_argument("--limit", type=int, help="First N cases only (smoke test)")
    args = ap.parse_args()

    import torch
    from t3.baselines import block_scores
    from t3.common import load_model
    from t3.runtime import run_episode
    from t3.schedules import TEST_SCHEDULES

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    rows_path = out / "rows.jsonl"
    done = {(r["case_id"], r["method"], r["schedule"]): r for r in (read_jsonl(rows_path) if rows_path.exists() else [])}
    d = load_json(ART / "decisions.json")
    prior = load_json(ART / "position_prior.json")
    folder = ART / "data" / "validation" / d["prompt_version"]
    cases = read_jsonl(folder / "inputs.jsonl.gz")[:args.limit]
    labels = {l["case_id"]: l for l in read_jsonl(folder / "labels.jsonl.gz")}
    tok = load_tokenizer()
    model = load_model(precision="bf16")
    jobs = [("full_cache", None)] + [(m, s) for s in TEST_SCHEDULES for m in args.methods]
    started = time.time()
    for n, case in enumerate(cases):
        label = labels[case["case_id"]]
        tasks.validate_pair(case, label, tok=tok)
        for method, schedule in jobs:
            if (case["case_id"], method, schedule) in done:
                continue
            with torch.no_grad():
                row = run_episode(model, tok, case, schedule, method,
                                  block_scores=block_scores(method, label, prior))
            kept = set(row["prefix_kept_positions"])
            s, e = label["evidence_token_span"]
            rec = {"case_id": case["case_id"], "method": method, "schedule": schedule,
                   "position_stratum": label["position_stratum"], "prediction": row["prediction_raw"],
                   "em": tasks.score(row["prediction_raw"], label["gold_aliases"]),
                   "evidence_kept": all(p in kept for p in range(s, e)),
                   "active_codes_kept": tasks.askable_retained(label, kept),
                   "header_blocks_kept": sum(all(p in kept for p in range(b * 16, b * 16 + 16)) for b in range(3)),
                   "resident_tokens_at_query": row["resident_tokens_at_query"],
                   "nominal_prefix_budget": row["nominal_prefix_budget"],
                   "selection_ms": row["timings_ms"]["policy"], "total_ms": row["timings_ms"]["total"],
                   "privileged_labels_used": row["privileged_labels_used"]}
            append_jsonl(rows_path, rec)
            done[(case["case_id"], method, schedule)] = rec
        print(f"case {n + 1}/{len(cases)} done, {time.time() - started:.0f}s", flush=True)

    rows = list(done.values())
    table = summarize(rows)
    record = {"schema": "t3-instruction-query-val-v1", "split": "validation", "cases": len(cases),
              "prompt_version": d["prompt_version"], "model_revision": MODEL_REVISION, "precision": "bf16",
              "device": torch.cuda.get_device_name(), "schedules": TEST_SCHEDULES, "methods": args.methods,
              "note": "Exploratory, validation only. oracle reads labels and is a privileged reference.",
              "summary": table, "git": git_state()}
    dump_json(out / "summary.json", record)
    print(f"{'method':<20}" + "".join(f"{s:>12}" for s in TEST_SCHEDULES + ["all"]) + "   (EM %, evidence kept %)")
    for m in ["full_cache"] + args.methods:
        if m == "full_cache":
            print(f"{m:<20}{100 * table['full_cache|None']['em']:>12.1f}")
            continue
        cells = [table.get(f"{m}|{s}") for s in TEST_SCHEDULES + ["all"]]
        print(f"{m:<20}" + "".join(f"{100 * c['em']:>6.1f}/{100 * c['evidence_kept']:>5.1f}" if c else f"{'-':>12}"
                                   for c in cells))


if __name__ == "__main__":
    main()
