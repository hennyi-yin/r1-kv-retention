"""Shared-runtime check: T3 runtime vs the T1 shared runtime on identical T3 inputs.

Both runtimes receive the same T3 validation case, schedule and method (a
heuristic baseline, full cache, or one of T2's nine main checkpoints loaded
through each side's own loader). Per pair, the check compares retained prefix
positions, the ordered sequence of evicted blocks, the prediction text and
token counts, and resident tokens at the query. T1 sources are read from a
directory extracted from the T1 branch (``--t1-src``); nothing in this
repository imports T1 code.

The random baseline uses the same block-sampling algorithm on both sides but a
different case-seed convention (T3: sha256("t3-random-v1:814:<case_id>");
T1/T2v2: 814 + first 32 bits of sha256(<case_id>)). The check runs random
twice: once with T1's seed injected into the T3 runtime (algorithm identity)
and once with each side's native seed (convention difference, reported, not
required to match).

Usage:
  python scripts/t3_interop_t1.py --t1-src results/t1_interop/src --t1-commit <sha> \
      --inputs <syn inputs> <qa inputs> --cases 2 --output OUT.json
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from t3 import runtime as t3_runtime  # noqa: E402
from t3.common import dump_json, git_state, load_model, load_tokenizer, read_jsonl  # noqa: E402
from t3.policy import load_checkpoint  # noqa: E402

BASELINES = ["sink_recent", "k_norm", "k_norm_min_diag"]


def t1_seed(case_id, baseline_seed=814):
    return baseline_seed + int(hashlib.sha256(case_id.encode()).hexdigest()[:8], 16)


def compare(a, b):
    t3_blocks = [s["block_id"] for e in a["eviction_events"] for s in e["steps"]]
    t1_blocks = [e["chosen_block"] for e in b["action_events"]]
    return {"same_retained_prefix": a["prefix_kept_positions"] == b["prefix_kept_positions"],
            "same_eviction_sequence": t3_blocks == t1_blocks,
            "same_prediction": a["prediction_raw"] == b["prediction_raw"],
            "same_generated_tokens": (a["generated_tokens"], a["stop_reason"]) == (b["generated_tokens"], b["stop_reason"]),
            "same_resident_at_query": a["resident_tokens_at_query"] == b["resident_tokens_at_query"],
            "t3_prediction": a["prediction_raw"], "t1_prediction": b["prediction_raw"],
            "t3_evicted_blocks": len(t3_blocks), "t1_evicted_blocks": len(t1_blocks)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t1-src", required=True)
    ap.add_argument("--t1-commit", required=True)
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--cases", type=int, default=2)
    ap.add_argument("--schedules", nargs="+", default=["early_drop", "late_drop", "fixed_448"])
    ap.add_argument("--output", required=True)
    ap.add_argument("--attribute", action="store_true",
                    help="Re-run only the prediction mismatches of an existing --output report with the T3 runtime "
                         "feeding the question in T1's 32-token pieces, and record the result in that report.")
    args = ap.parse_args()
    src = Path(args.t1_src).resolve()
    sys.path.insert(1, str(src / "scripts"))
    from t1.policies import load_checkpoint as t1_load
    from t1.runtime import run as t1_run

    index = json.loads((src / "artifacts" / "t2_v1" / "checkpoint_index.json").read_text(encoding="utf-8"))
    main_ckpts = [c for c in index["checkpoints"] if c["role"] == "main"]
    tok = load_tokenizer()
    model = load_model()
    methods = [(m, m, None, None, None) for m in BASELINES]
    for c in main_ckpts:
        path = src / "artifacts" / "t2_v1" / c["checkpoint"]
        mine, info = load_checkpoint(str(path), "cuda")
        theirs, _ = t1_load(str(path), "bf16", "cuda")
        if info["checkpoint_sha256"] != c["checkpoint_sha256"]:
            raise SystemExit(f"Checkpoint hash mismatch for {c['checkpoint_id']}")
        methods.append((c["checkpoint_id"], "rl", mine, theirs, c["checkpoint_sha256"]))

    if args.attribute:
        return attribute(args, model, tok, methods, t1_run)
    native_seed = t3_runtime.case_random_seed
    checks, random_native = [], []
    for path in args.inputs:
        for case in read_jsonl(path)[:args.cases]:
            def add(name, method, schedule, mine=None, theirs=None, sha=None, t1_schedule=None):
                a = t3_runtime.run_episode(model, tok, case, schedule, method, policy=mine)
                b, _, _ = t1_run(model, tok, case, t1_schedule or schedule, method, policy=theirs)
                row = {"case_id": case["case_id"], "task_id": case["task_id"], "method": name,
                       "schedule_id": schedule, "checkpoint_sha256": sha, **compare(a, b),
                       "t3_policy_calls_after_prefix": a["policy_calls_after_prefix"]}
                print(json.dumps(row), flush=True)
                return row
            checks.append(add("full_cache", "full_cache", "unconstrained", t1_schedule="fixed_512"))
            for schedule in args.schedules:
                for name, method, mine, theirs, sha in methods:
                    checks.append(add(name, method, schedule, mine, theirs, sha))
                # random: algorithm identity under T1's seed, then native conventions
                t3_runtime.case_random_seed = lambda cid, b=814: t1_seed(cid, b)
                try:
                    checks.append(add("random(t1_seed)", "random", schedule))
                finally:
                    t3_runtime.case_random_seed = native_seed
                random_native.append(add("random(native_seeds)", "random", schedule))
    keys = ["same_retained_prefix", "same_eviction_sequence", "same_prediction", "same_generated_tokens",
            "same_resident_at_query"]
    report = {"t1_runtime_commit": args.t1_commit,
              "t1_source_sha256": {str(p.relative_to(src)).replace("\\", "/"): hashlib.sha256(p.read_bytes()).hexdigest()
                                   for p in sorted((src / "scripts").rglob("*.py"))
                                   if p.parent.name in ("t1", "t2", "t2v2") or p.name in ("r1_common.py", "r1_feasibility.py", "t2_policy.py")},
              "t2_checkpoints": [{k: c[k] for k in ("checkpoint_id", "training_setting", "policy_seed", "checkpoint_sha256")}
                                 for c in main_ckpts],
              "t3_git": git_state(), "inputs": args.inputs, "runs": len(checks),
              "matches": {k: sum(c[k] for c in checks) for k in keys},
              "pass": bool(checks) and all(all(c[k] for k in keys) for c in checks),
              "random_seed_conventions": {
                  "t3": "int(sha256('t3-random-v1:814:' + case_id)[:16], 16)",
                  "t1_t2v2": "814 + int(sha256(case_id)[:8], 16)",
                  "native_runs": len(random_native),
                  "native_same_eviction_sequence": sum(c["same_eviction_sequence"] for c in random_native)},
              "checks": checks, "random_native_checks": random_native}
    dump_json(args.output, report)
    print({k: v for k, v in report.items() if k not in ("checks", "random_native_checks", "t1_source_sha256", "t2_checkpoints")})


def attribute(args, model, tok, methods, t1_run):
    report = json.loads(Path(args.output).read_text(encoding="utf-8"))
    cases = {c["case_id"]: c for path in args.inputs for c in read_jsonl(path)}
    by_name = {name: (method, mine, theirs) for name, method, mine, theirs, _ in methods}
    rows = []
    for c in report["checks"]:
        if c["same_prediction"]:
            continue
        method, mine, theirs = by_name[c["method"]]
        case = cases[c["case_id"]]
        whole = t3_runtime.run_episode(model, tok, case, c["schedule_id"], method, policy=mine)
        pieces = t3_runtime.run_episode(model, tok, case, c["schedule_id"], method, policy=mine, query_chunk_tokens=32)
        t1, _, _ = t1_run(model, tok, case, c["schedule_id"], method, policy=theirs)
        row = {"case_id": c["case_id"], "method": c["method"], "schedule_id": c["schedule_id"],
               "query_tokens": len(case["query_ids"]),
               "t3_whole_query": whole["prediction_raw"], "t3_query_in_32_token_pieces": pieces["prediction_raw"],
               "t1": t1["prediction_raw"], "same_retained_prefix": whole["prefix_kept_positions"] == t1["prefix_kept_positions"],
               "t3_pieces_equals_t1": pieces["prediction_raw"] == t1["prediction_raw"],
               "mismatch_reproduced_with_whole_query": whole["prediction_raw"] != t1["prediction_raw"]}
        print(json.dumps(row), flush=True)
        rows.append(row)
    report["query_chunk_attribution"] = {
        "explanation": "T1 feeds the question in 32-token forward passes; T3 and the T2 bridge feed it in one pass. "
                       "The math is identical, but BF16 attention kernels round differently and can flip a near-tie "
                       "argmax during decoding. Eviction decisions are unaffected (they end before the question).",
        "mismatches": len(rows), "explained_by_query_chunking": sum(r["t3_pieces_equals_t1"] for r in rows), "rows": rows}
    keys = ["same_retained_prefix", "same_eviction_sequence", "same_generated_tokens", "same_resident_at_query"]
    report["pass_eviction_and_occupancy"] = all(all(c[k] for k in keys) for c in report["checks"])
    report["pass_outputs_after_query_chunk_alignment"] = bool(rows) and all(r["t3_pieces_equals_t1"] for r in rows)         or not rows
    dump_json(args.output, report)
    print({k: report[k] for k in ("pass_eviction_and_occupancy", "pass_outputs_after_query_chunk_alignment")},
          report["query_chunk_attribution"]["explained_by_query_chunking"], "/", len(rows))


if __name__ == "__main__":
    main()
