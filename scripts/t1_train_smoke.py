"""One diagnostic REINFORCE update through the shared T1 interface."""
import argparse
import json
import torch
from r1_common import ROOT
from t1.policies import load_checkpoint
from t1.queue import write_atomic
from t1.runtime import load_model, run
from t1.schedules import standard_plans
from t1_run import read_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    output = ROOT/args.output
    if output.exists(): raise ValueError("Fresh diagnostic output required")
    model, tok = load_model("bf16", args.model_dir)
    policy, metadata = load_checkpoint(ROOT/"artifacts/t2_v1/checkpoints/shock_seed7917.pt", "bf16")
    initial = {k: v.detach().clone() for k, v in policy.named_parameters()}
    model_versions = [p._version for p in model.parameters()]
    case = read_rows(ROOT/"configs/t1/reproduction/cases.jsonl")[0]
    generator = torch.Generator(device="cuda").manual_seed(38001)
    row, logp, entropy = run(model, tok, case, "early_drop", "rl", policy,
                             train=True, generator=generator)
    assert logp is not None and entropy is not None
    # A fixed diagnostic advantage checks the gradient path without changing
    # or redefining the task reward, and is not counted as trained evidence.
    loss = -logp - .01*entropy
    optimizer = torch.optim.Adam(policy.parameters(), lr=.0001)
    optimizer.zero_grad(); loss.backward()
    finite = all(p.grad is not None and torch.isfinite(p.grad).all() for p in policy.parameters())
    grad_norm = float(torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.))
    optimizer.step()
    changed = sum(not torch.equal(initial[k], p) for k,p in policy.named_parameters())
    frozen = all(not p.requires_grad and p.grad is None and p._version == v for p,v in zip(model.parameters(),model_versions))
    custom, _, _ = run(model, tok, case, "external_repeated_drop", "sink_recent",
                       capacity_plan=standard_plans(len(case["prefix_ids"]))["repeated_drop"])
    custom_ok = custom["no_resurrection"] and all(t["resident_tokens_after_append"] <= t["capacity"] for t in custom["prefix_trace"])
    report = {"pass": bool(finite and grad_norm > 0 and changed and frozen and custom_ok),
              "backend": "real_cuda", "runtime_version": row["runtime_version"],
              "finite_controller_gradients": bool(finite), "gradient_norm_before_clip": grad_norm,
              "controller_tensors_changed": changed, "llm_frozen_all_parameters": frozen,
              "diagnostic_fixed_advantage": 1., "counts_as_training_experiment": False,
              "released_checkpoint_modified": False, "checkpoint": metadata,
              "external_repeated_drop_pass": bool(custom_ok),
              "external_schedule_sha256": custom["schedule_sha256"],
              "case_id": case["case_id"], "split": case["split"],
              "prefix_freeze": row["query_policy_calls"] == row["query_evictions"] == 0}
    write_atomic(output/"check.json", report)
    print(json.dumps({k:v for k,v in report.items() if k != "checkpoint"}))
    assert report["pass"]


if __name__ == "__main__": main()
