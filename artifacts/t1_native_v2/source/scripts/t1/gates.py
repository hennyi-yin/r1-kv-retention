"""Real-model cache equivalence, causality, and prefix-freeze acceptance."""
import copy

import torch
from transformers import DynamicCache
from r1_feasibility import distribution_diff
from t2.eviction import compact
from .runtime import forward, run
from .schedules import standard_plans, check_pair


def engineering(model, tok, case, policy):
    device = next(model.parameters()).device
    inference_dtype = next(model.parameters()).dtype
    # Numerical equivalence is checked in FP32 to separate cache correctness
    # from shape-dependent BF16 SDPA rounding. Episode checks use run precision.
    model.float()
    ids = torch.tensor(case["prefix_ids"][:288], device=device)
    empty = torch.empty(0, dtype=torch.long, device=device)
    with torch.no_grad():
        full = model(input_ids=ids[None], use_cache=False).logits
    prefix = DynamicCache()
    _, _ = forward(model, ids[:256], prefix, empty, torch.arange(256, device=device))
    keep = torch.tensor(sorted(set(list(range(8))+list(range(8,224,4))+list(range(224,256)))), device=device)
    sparse = copy.deepcopy(prefix)
    before = sum(x.untyped_storage().nbytes() for l in sparse.layers for x in [l.keys, l.values])
    compact(sparse, keep)
    after = sum(x.untyped_storage().nbytes() for l in sparse.layers for x in [l.keys, l.values])
    out_sparse, _ = forward(model, ids[256:], sparse, keep, torch.arange(256,288,device=device))
    backing = copy.deepcopy(prefix)
    visible = torch.cat([torch.isin(torch.arange(256,device=device),keep),torch.ones(32,dtype=torch.bool,device=device)])
    out_mask, _ = forward(model, ids[256:], backing, torch.arange(256,device=device), torch.arange(256,288,device=device), visible)
    chunked = copy.deepcopy(prefix)
    out_chunk, _ = forward(model, ids[256:], chunked, torch.arange(256,device=device), torch.arange(256,288,device=device))
    changed = ids[256:].clone()
    changed[-8:] = tok.encode(" a different future phrase. "*5, add_special_tokens=False, return_tensors="pt")[0,:8].to(device)
    causal_cache = copy.deepcopy(prefix)
    compact(causal_cache, keep)
    out_changed, _ = forward(model, changed, causal_cache, keep, torch.arange(256,288,device=device))
    comparisons = {"compact_vs_mask": distribution_diff(out_sparse.logits, out_mask.logits),
                   "chunked_vs_full": distribution_diff(out_chunk.logits, full[:,256:]),
                   "future_perturbation": distribution_diff(out_sparse.logits[:,:24], out_changed.logits[:,:24])}
    del prefix, sparse, backing, chunked, causal_cache, full, out_sparse, out_mask, out_chunk, out_changed
    model.to(dtype=inference_dtype)
    torch.cuda.empty_cache()
    records = []
    for method in ["sink_recent", "rl"]:
        for schedule in ["early_drop", "late_drop"]:
            row = run(model, tok, case, schedule, method, policy if method == "rl" else None)
            if any(t["resident_tokens_before_append"] > t["capacity"] or t["resident_tokens_after_append"] > t["capacity"] for t in row["prefix_trace"]):
                raise RuntimeError("Gate capacity check failed")
            records.append(row)
    changed_case = copy.deepcopy(case)
    changed_case["query_ids"] = tok.encode("\nA completely different later question. Answer briefly.", add_special_tokens=False)
    alternative = run(model, tok, changed_case, "early_drop", "rl", policy)
    original = next(r for r in records if r["method_id"] == "rl" and r["schedule_id"] == "early_drop")
    hidden_query_check = original["prefix_kept_positions"] == alternative["prefix_kept_positions"]
    result = {"comparisons": comparisons, "equivalence_precision": "fp32", "episode_precision": str(inference_dtype),
              "kv_bytes_before": before, "kv_bytes_after": after,
              "resident_before": 256, "resident_after": len(keep),
              "hidden_query_does_not_change_prefix_selection": hidden_query_check,
              "prefix_freeze": all(r["policy_calls_after_prefix"] == r["evictions_after_prefix"] == 0 for r in records),
              "no_resurrection": all(r["no_resurrection"] for r in records),
              "timing_pair": check_pair(standard_plans(len(case["prefix_ids"]))["early_drop"], standard_plans(len(case["prefix_ids"]))["late_drop"])}
    result["pass"] = all(x["max_js"] < .001 and x["argmax_agreement"] >= .95 for x in comparisons.values()) and after < before and hidden_query_check and result["prefix_freeze"] and result["no_resurrection"]
    if not result["pass"]:
        raise RuntimeError(str(result))
    return result, records
