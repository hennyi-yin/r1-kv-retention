"""Shared-eligibility check: T3 runtime vs the T2 bridge runtime on identical T3 inputs.

For each case and schedule, both runtimes stream the same prefix with the same
greedy method (a T2 checkpoint, sink_recent, or k_norm). The retained prefix
positions and generated token IDs must match exactly. The T2 bridge source is
read from a directory extracted from its branch (``--t2-src``); nothing in this
repository imports T2 training code.

Usage:
  python scripts/t3_interop.py --t2-src results/t2_interop/src --checkpoints CK1.pt CK2.pt \
      --inputs artifacts/t3_m2/data/validation/<prompt>/inputs.jsonl.gz --cases 6 --output OUT.json
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from t3.common import dump_json, git_state, load_model, load_tokenizer, read_jsonl  # noqa: E402
from t3.policy import load_checkpoint  # noqa: E402
from t3.runtime import run_episode  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t2-src", required=True)
    ap.add_argument("--t2-commit", required=True)
    ap.add_argument("--checkpoints", nargs="+", required=True)
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--cases", type=int, default=6)
    ap.add_argument("--schedules", nargs="+", default=["early_drop", "late_drop", "fixed_448"])
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    sys.path.insert(0, str(Path(args.t2_src).resolve()))
    import t2_runtime  # T2 bridge (codex/t2-training)
    from t2_policy import load_policy as t2_load

    tok = load_tokenizer()
    model = load_model()
    methods = []
    for ck in args.checkpoints:
        mine, info = load_checkpoint(ck, "cuda")
        theirs, _ = t2_load(ck, device="cuda")
        methods.append((info["checkpoint_id"], "rl", mine, theirs, info["checkpoint_sha256"]))
    methods += [("sink_recent", "sink_recent", None, None, None), ("k_norm", "k_norm", None, None, None)]
    checks = []
    for path in args.inputs:
        for case in read_jsonl(path)[:args.cases]:
            t2_case = t2_runtime.Case(case["case_id"], case["task_id"], case["split"], case["prefix_ids"],
                                      case["query_ids"], case["decode"])
            for name, method, mine, theirs, sha in methods:
                for schedule in args.schedules:
                    a = run_episode(model, tok, case, schedule, method, policy=mine)
                    b, _, _ = t2_runtime.run_episode(model, t2_case, schedule, policy=theirs, method=method)
                    checks.append({"case_id": case["case_id"], "task_id": case["task_id"], "method": name,
                                   "schedule_id": schedule, "checkpoint_sha256": sha,
                                   "same_retained_prefix": a["prefix_kept_positions"] == b["prefix_positions"],
                                   "same_generated_ids": a["generated_token_ids"] == b["generated_token_ids"],
                                   "same_resident_at_query": a["resident_tokens_at_query"] == b["resident_tokens_at_query"],
                                   "t3_evictions": a["evicted_blocks"], "t2_evictions": b["eviction_count"],
                                   "t3_policy_calls_after_prefix": a["policy_calls_after_prefix"]})
                    print(json.dumps(checks[-1]), flush=True)
    keys = ["same_retained_prefix", "same_generated_ids", "same_resident_at_query"]
    report = {"t2_bridge_commit": args.t2_commit,
              "t2_bridge_source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                          for p in sorted(Path(args.t2_src).glob("*.py"))},
              "t3_git": git_state(), "inputs": args.inputs, "runs": len(checks),
              "matches": {k: sum(c[k] for c in checks) for k in keys},
              "pass": bool(checks) and all(all(c[k] for k in keys) for c in checks), "checks": checks}
    dump_json(args.output, report)
    print({k: v for k, v in report.items() if k != "checks"})


if __name__ == "__main__":
    main()
