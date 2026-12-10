"""B4a failure analysis driver (descriptive, not part of the declared tests).

    python artifacts/t3_v3/final/drivers/failure_analysis.py --scored scored.jsonl --report artifacts/t3_v3/final/report \
        --output artifacts/t3_v3/final

1. Evidence decomposition over every final row on the contrast schedules (early_drop, late_drop): per task and method,
   the share of episodes whose gold evidence span stayed resident, and exact match given retained / evicted evidence.
2. Error-type annotation of every sampled failure example in report/failure_examples.jsonl. The type of each wrong row
   follows from recorded fields only, so the annotation is reproducible and was not tuned on outcomes:
     evidence_evicted            evidence_retained is false
     format_or_truncation        evidence retained, answer wrong and format_ok false
     evidence_kept_wrong_answer  evidence retained, answer wrong, format ok
   A wrong full-cache reference is recorded as `full_cache_also_wrong` (model or task limitation, not compression).
   An example's type is the most frequent type over the rows that are wrong on the side(s) the category says failed.
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "scripts"))
import t3_v3_analysis as A  # noqa: E402
from t3.common import dump_json, read_jsonl  # noqa: E402

SCHEDULES = ("early_drop", "late_drop")
FAILED_SIDES = {"a_only_correct": ("b",), "b_only_correct": ("a",), "both_wrong_full_cache_right": ("a", "b"),
                "both_wrong_full_cache_wrong": ("a", "b")}


def row_type(r):
    if r["exact_match"]:
        return None
    if r.get("evidence_retained") is False:
        return "evidence_evicted"
    return "format_or_truncation" if r.get("format_ok") is False else "evidence_kept_wrong_answer"


def decomposition(rows):
    cells = defaultdict(Counter)
    for r in rows:
        if r["schedule_id"] not in SCHEDULES:
            continue
        label, _ = A.policy_identity(r)
        kept = bool(r.get("evidence_retained"))
        cells[(r["task_id"], label)][(kept, int(r["exact_match"]))] += 1
    out = []
    for (task, label), c in sorted(cells.items()):
        kept, gone = c[(True, 0)] + c[(True, 1)], c[(False, 0)] + c[(False, 1)]
        out.append({"task": task, "method": label, "episodes": kept + gone,
                    "evidence_retained_share": kept / (kept + gone),
                    "em_given_retained": c[(True, 1)] / kept if kept else None,
                    "em_given_evicted": c[(False, 1)] / gone if gone else None,
                    "em": (c[(True, 1)] + c[(False, 1)]) / (kept + gone)})
    return out


def annotate(examples, rows):
    index = {}
    for r in rows:
        label, seed = A.policy_identity(r)
        index[(r["case_id"], r["prompt_version"], r["schedule_id"], label, None if seed is None else str(seed))] = r
    out = []
    for e in examples:
        types, seen = Counter(), []
        for side in FAILED_SIDES[e["category"]]:
            for seed in e[f"{side}_rows"]:
                r = index[(e["case_id"], e["prompt_version"], e["schedule"], e[side], None if seed == "None" else seed)]
                t = row_type(r)
                if t:
                    types[t] += 1
                    seen.append({"side": side, "method": e[side], "seed": seed, "type": t,
                                 "evidence_retained": r.get("evidence_retained"), "format_ok": r.get("format_ok"),
                                 "stop_reason": r.get("stop_reason")})
        full = index.get((e["case_id"], e["prompt_version"], None, "full_cache", None))
        error_type = types.most_common(1)[0][0] if types else "none"
        if full is not None and not full["exact_match"]:
            error_type = "full_cache_also_wrong"
        out.append({"contrast": e["contrast"], "category": e["category"], "case_id": e["case_id"],
                    "schedule": e["schedule"], "group": e["group"], "error_type": error_type,
                    "wrong_rows": seen, "row_type_counts": dict(types)})
    return out


def markdown(decomp, notes):
    lines = ["# Final failure analysis (descriptive)", "",
             "Not part of the declared tests: no p values, no multiplicity claims. Early and late drop pooled; "
             "policy rows pool their three seeds.", "",
             "## Evidence retention and exact match", "",
             "| Task | Method | episodes | evidence retained | EM \\| retained | EM \\| evicted | EM |",
             "|---|---|---:|---:|---:|---:|---:|"]
    f = lambda x: "—" if x is None else f"{100 * x:.1f}"  # noqa: E731
    for d in decomp:
        lines.append(f"| {d['task']} | `{d['method']}` | {d['episodes']} | {f(d['evidence_retained_share'])} | "
                     f"{f(d['em_given_retained'])} | {f(d['em_given_evicted'])} | {f(d['em'])} |")
    lines += ["", "## Error types of the sampled failure examples", "",
              "Rule (recorded fields only): `evidence_evicted` if the gold evidence span was not resident; otherwise "
              "`format_or_truncation` if the answer failed the format check, else `evidence_kept_wrong_answer`; "
              "`full_cache_also_wrong` if even the full cache missed the case.", "",
              "| Contrast | Category | examples | error types |", "|---|---|---:|---|"]
    groups = defaultdict(Counter)
    for n in notes:
        groups[(n["contrast"], n["category"])][n["error_type"]] += 1
    for (c, cat), cnt in sorted(groups.items()):
        lines.append(f"| {c} | {cat} | {sum(cnt.values())} | " +
                     ", ".join(f"{k} {v}" for k, v in cnt.most_common()) + " |")
    total = Counter(n["error_type"] for n in notes)
    lines += ["", "All sampled examples: " + ", ".join(f"{k} {v}" for k, v in total.most_common()) + ".", ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scored", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    rows = list(read_jsonl(args.scored))
    examples = [e for e in read_jsonl(Path(args.report) / "failure_examples.jsonl") if "annotation" in e]
    decomp = decomposition(rows)
    notes = annotate(examples, rows)
    out = Path(args.output)
    dump_json(out / "evidence_decomposition.json", decomp)
    with open(out / "failure_annotations.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for n in notes:
            fh.write(json.dumps(n, ensure_ascii=False, sort_keys=True) + "\n")
    (out / "failure_analysis.md").write_text(markdown(decomp, notes), encoding="utf-8", newline="\n")
    print(json.dumps({"examples": len(notes), "types": dict(Counter(n["error_type"] for n in notes))}, indent=1))


if __name__ == "__main__":
    main()
