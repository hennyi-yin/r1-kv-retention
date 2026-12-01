"""Prefix-only retention. Runner receives inputs, never labels/evidence metadata."""
import hashlib
import random
import time

import torch
from transformers import DynamicCache

from t2.eviction import evict
from .contract import VERSION, budgets, plan
from .tasks import context_hash

METHODS = {"rl": "policy", "untrained": "policy", "position_only": "position_only",
           "sink_recent": "recent", "k_norm": "norm_max", "k_norm_min_diag": "norm",
           "random": "random", "full_cache": "full"}


def kv_bytes(cache):
    return sum(x.untyped_storage().nbytes() for layer in cache.layers for x in [layer.keys, layer.values])


def run(model, tokenizer, case, schedule, method, policy=None, train=False,
        generator=None, history_features=True, baseline_seed=814, detailed=False,
        synchronized_timing=False, forward_fn=None, cache_factory=DynamicCache,
        capacity_plan=None):
    if method not in METHODS:
        raise ValueError("Unsupported T3 method")
    internal = METHODS[method]
    if train and method != "rl":
        raise ValueError("Only rl is trainable")
    device = next(model.parameters()).device
    if forward_fn is None:
        from r1_feasibility import forward as forward_fn
    base_forward = forward_fn
    forward_ms = 0.0
    prefill_ms, answer_ms = 0.0, 0.0
    def sync():
        if device.type == "cuda": torch.cuda.synchronize(device)
        elif device.type == "mps": torch.mps.synchronize()
    def timed_forward(*args, **kwargs):
        nonlocal forward_ms, prefill_ms, answer_ms
        if synchronized_timing: sync()
        before = time.perf_counter()
        result = base_forward(*args, **kwargs)
        if synchronized_timing: sync()
        elapsed = (time.perf_counter()-before)*1000
        forward_ms += elapsed
        if nextpos < len(case["prefix_ids"]): prefill_ms += elapsed
        else: answer_ms += elapsed
        return result
    forward_fn = timed_forward
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    sync(); started = time.perf_counter()
    base_gpu_bytes = torch.cuda.memory_allocated(device) if device.type == "cuda" else None
    cache = cache_factory()
    pos = torch.empty(0, dtype=torch.long, device=device)
    per_case_seed = baseline_seed+int(hashlib.sha256(case["case_id"].encode()).hexdigest()[:8], 16)
    rng = random.Random(per_case_seed)
    logs, entropies, events, trace, deleted = [], [], [], [], set()
    prefix = case["prefix_ids"]
    if capacity_plan is None:
        rows = plan(len(prefix), schedule)
    else:
        from t1.schedules import validate_plan
        rows = validate_plan(capacity_plan, len(prefix))
    oldcap, nextpos, transient_peak, resident_peak, bytes_peak = rows[0]["capacity"], 0, 0, 0, 0
    def observe():
        nonlocal resident_peak, bytes_peak
        resident_peak = max(resident_peak, len(pos))
        bytes_peak = max(bytes_peak, kv_bytes(cache))
    def enforce(capacity, delta, chunk_index, boundary):
        nonlocal pos
        if internal == "full":
            return
        before = len(events)
        pos, lp, en, drop = evict(cache, pos, capacity, internal, policy, train, rng,
            delta, generator, history_features, diagnostics=events,
            synchronize=sync if synchronized_timing else None, capture_candidates=detailed)
        for e in events[before:]:
            e.update(phase="prefix", chunk_index=chunk_index, boundary=boundary)
        logs.extend(lp); entropies.extend(en); deleted.update(drop)
        if len(pos) > capacity or deleted.intersection(pos.tolist()):
            raise RuntimeError("Capacity or irreversible deletion violated")
    for i, row in enumerate(rows):
        cap = row["capacity"]
        enforce(cap, cap-oldcap, i, "before_append")
        before = len(pos)
        ids = torch.tensor(prefix[row["start"]:row["end"]], device=device)
        positions = torch.arange(nextpos, nextpos+len(ids), device=device)
        out, pos = forward_fn(model, ids, cache, pos, positions)
        nextpos += len(ids)
        transient_peak = max(transient_peak, len(pos))
        observe()  # Include append allocations BEFORE compaction in KV peaks.
        enforce(cap, cap-oldcap, i, "after_append")
        observe()
        trace.append({"chunk_index": i, "chunk_tokens": len(ids), "start": row["start"],
                      "end": row["end"], "capacity": cap,
                      "resident_tokens_before_append": before,
                      "resident_tokens_after_append": len(pos), "resident_kv_bytes": kv_bytes(cache)})
        oldcap = cap
    # Freeze selected prefix. Query and generated KV may exceed the prefix cap.
    at_query, at_query_bytes = len(pos), kv_bytes(cache)
    kept_prefix = pos.tolist()
    prefix_event_count = len(events)
    for start in range(0, len(case["query_ids"]), 32):
        ids = torch.tensor(case["query_ids"][start:start+32], device=device)
        positions = torch.arange(nextpos, nextpos+len(ids), device=device)
        out, pos = forward_fn(model, ids, cache, pos, positions)
        nextpos += len(ids)
        observe()
    stop_ids = set(case["decode"]["stop_token_ids"])
    eos = model.generation_config.eos_token_id
    stop_ids.update(eos if isinstance(eos, list) else ([] if eos is None else [eos]))
    if tokenizer.eos_token_id is not None:
        stop_ids.add(tokenizer.eos_token_id)
    emitted, written, reason = [], 0, "length"
    for step in range(case["decode"]["max_new_tokens"]):
        token = int(out.logits[0, -1].argmax())
        emitted.append(token)
        if token in stop_ids:
            reason = "stop_token"
            break
        if step+1 == case["decode"]["max_new_tokens"]:
            break
        positions = torch.tensor([nextpos], device=device)
        out, pos = forward_fn(model, torch.tensor([token], device=device), cache, pos, positions)
        nextpos += 1; written += 1
        observe()
    if len(events) != prefix_event_count or deleted.intersection(pos.tolist()):
        raise RuntimeError("Policy called after prefix freeze or deleted prefix resurrected")
    if not set(kept_prefix).issubset(pos.tolist()):
        raise RuntimeError("Frozen prefix selection changed during question/decoding")
    sync()
    record = {"schema_version": VERSION, "case_id": case["case_id"], "task_id": case["task_id"],
        "split": case["split"], "schedule_id": schedule, "method_id": method, "status": "ok",
        "prediction_raw": tokenizer.decode(emitted, skip_special_tokens=True),
        "stop_reason": reason, "generated_tokens": len(emitted),
        "generated_tokens_written_to_kv": written, "prefix_trace": trace,
        "resident_tokens_at_query": at_query, "resident_kv_bytes_at_query": at_query_bytes,
        "peak_resident_tokens": resident_peak, "peak_resident_kv_bytes": bytes_peak,
        "peak_prefix_transient_tokens": transient_peak,
        "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        "base_gpu_allocated_bytes": base_gpu_bytes,
        "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None,
        "timings_ms": {"policy": sum(e["policy_ms"] for e in events),
                       "compaction": sum(e["compaction_ms"] for e in events),
                       "forward": forward_ms, "forward_prefill": prefill_ms,
                       "forward_answer": answer_ms, "total": (time.perf_counter()-started)*1000},
        "timing_protocol": "synchronized_per_eviction" if synchronized_timing else "host_enqueue_per_eviction_total_synchronized",
        "baseline_seed": per_case_seed if method == "random" else None,
        "context_hash": context_hash(prefix), "input_hash": hashlib.sha256(str((prefix,case["query_ids"],case["decode"])).encode()).hexdigest(),
        "schedule_stats": budgets(rows), "action_events": events,
        "no_resurrection": True, "query_policy_calls": 0, "query_evictions": 0,
        "prefix_kept_positions": kept_prefix, "prefix_deleted_positions": sorted(deleted)}
    return record, torch.stack(logs).sum() if logs else None, torch.stack(entropies).mean() if entropies else None
