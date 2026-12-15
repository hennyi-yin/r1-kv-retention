"""T3 evaluation episode under the prefix-only decision boundary.

The runner receives a case *input* (token IDs and decoding settings) and never
a label. During prefix streaming it enforces a falling capacity before the next
64-token chunk and enforces the active capacity after each append. After the
last prefix chunk, the retained prefix is frozen: the question and generated
tokens are appended without eviction and without policy calls.

Eviction acts on 16-token groups of original positions. A group is protected if
it contains a resident token with original position < 8 or within the
48-position window ending at the latest resident token. One eviction removes
the whole resident group from every layer and head (physical compaction).
"""

import hashlib
import random
import sys
import time
from pathlib import Path

import torch
from transformers import DynamicCache

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from r1_feasibility import cache_bytes, compact, forward  # noqa: E402

from .common import BLOCK_TOKENS, CHUNK_TOKENS, RECENT_WINDOW, RUNTIME_VERSION, SINK_TOKENS, context_hash, obj_hash  # noqa: E402
from .schedules import capacities  # noqa: E402

CONSTRAINED = ["sink_recent", "k_norm", "k_norm_min_diag", "random", "rl", "position_prior", "oracle",
               "instruction_query"]
# Baselines driven by fixed per-block keep scores (t3.baselines): the position prior is fitted on train labels
# only; the oracle reads the case's own labels and is a privileged reference, never a constrained competitor.
SCORED = ["position_prior", "oracle"]
REFERENCE = ["full_cache", "closed_book"]
BASELINE_SEED = 814

# Feature order shared with T2 checkpoints (schema r1-t2-policy-v1).
RL_FEATURES = ["relative_position", "key_rms_div10", "value_rms_div10", "resident_div1024",
               "capacity_div1024", "capacity_delta_div1024", "block_fraction", "block_index_div128",
               "constant"]


def case_random_seed(case_id, baseline_seed=BASELINE_SEED):
    """Case-level stream shared across schedules; independent of training and generation seeds."""
    return int(hashlib.sha256(f"t3-random-v1:{baseline_seed}:{case_id}".encode()).hexdigest()[:16], 16)


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class Episode:
    def __init__(self, model, case, schedule_id, method, policy=None, baseline_seed=BASELINE_SEED,
                 record_candidates=False, query_chunk_tokens=None, forward_fn=None,
                 profile=False, capacity_plan=None, block_scores=None):
        if method not in CONSTRAINED + REFERENCE:
            raise ValueError(f"Unknown method {method}")
        if (block_scores is not None) != (method in SCORED):
            raise ValueError("block_scores are required for, and only for, position_prior and oracle")
        if block_scores is not None and (len(block_scores) != -(-len(case["prefix_ids"]) // BLOCK_TOKENS)
                                         or not all(isinstance(x, (int, float)) for x in block_scores)):
            raise ValueError("One numeric keep score per 16-token prefix block required")
        self.block_scores = list(block_scores) if block_scores is not None else None
        if method == "rl" and policy is None:
            raise ValueError("rl requires a policy")
        self.model, self.case, self.method, self.policy = model, case, method, policy
        self.schedule_id = schedule_id
        self.constrained = method in CONSTRAINED
        self.query_chunk_tokens = query_chunk_tokens
        self.forward_fn = forward_fn or forward
        self.profile = profile
        self.forward_ms = {"prefix": 0., "answer": 0.}
        self.capacity_plan = capacity_plan
        if capacity_plan is not None:
            from t1.schedules import validate_plan
            self.capacity_plan = validate_plan(capacity_plan, len(case["prefix_ids"]))
        expected = getattr(policy, "expected_precision", None)
        if expected and str(next(model.parameters()).dtype).removeprefix("torch.") != {"fp16":"float16", "bf16":"bfloat16", "fp32":"float32"}[expected]:
            raise ValueError("Native checkpoint precision differs from model; declare and validate precision transfer separately")
        self.caps = ([r["capacity"] for r in self.capacity_plan] if self.capacity_plan is not None else capacities(schedule_id)) if self.constrained else None
        self.device = next(model.parameters()).device
        self.cache = DynamicCache()
        self.pos = torch.empty(0, dtype=torch.long, device=self.device)
        self.deleted = set()
        self.events = []
        self.policy_calls = 0
        self.policy_ms = 0.0
        self.compaction_ms = 0.0
        self.seed = case_random_seed(case["case_id"], baseline_seed) if method == "random" else None
        self.rng = random.Random(self.seed)
        self.record_candidates = record_candidates
        self.frozen = False

    def _forward(self, ids, positions, phase):
        if self.profile: _sync()
        start = time.perf_counter()
        result = self.forward_fn(self.model, ids, self.cache, self.pos, positions)
        if self.profile: _sync()
        self.forward_ms[phase] += (time.perf_counter()-start)*1000
        return result

    # ------------------------------------------------------------ eviction
    def _block_stats(self, positions):
        from t2.block_ops import block_layout, block_rms
        layout = block_layout(positions)
        eligible = layout.eligible
        return (layout.ids[eligible], layout.counts[eligible].float(), layout.mean_positions[eligible],
                block_rms(self.cache.layers[-1].keys, layout)[eligible],
                block_rms(self.cache.layers[-1].values, layout)[eligible], layout.newest)

    def enforce(self, cap, delta, chunk_index, boundary):
        if self.frozen:
            raise RuntimeError("Eviction requested after the prefix freeze")
        if not self.constrained or len(self.pos) <= cap:
            return
        from t2.eviction import evict
        before = len(self.pos)
        collected = []
        scores, probe_ms = (self.block_scores if self.method in SCORED else self.policy), 0.0
        if self.method == "instruction_query":
            # Exploratory, training-free: re-read the prefix instruction and keep what it attends to (t3.instruction_query).
            from .instruction_query import keep_scores
            _sync()
            probe_start = time.perf_counter()
            scores = keep_scores(self.model, self.cache, self.pos, self.case["prefix_ids"], self.forward_fn,
                                 -(-len(self.case["prefix_ids"]) // BLOCK_TOKENS))
            _sync()
            probe_ms = (time.perf_counter() - probe_start) * 1000
        self.pos, _, _, dropped = evict(self.cache, self.pos, cap,
            {"sink_recent": "recent", "k_norm": "norm_max", "k_norm_min_diag": "norm",
             "random": "random", "rl": "policy", "position_prior": "scores", "oracle": "scores",
             "instruction_query": "scores"}[self.method],
            scores, False, self.rng, delta,
            history_features=getattr(self.policy, "history_features", True), diagnostics=collected,
            synchronize=_sync, capture_candidates=self.record_candidates)
        self.deleted.update(dropped)
        steps = []
        for event in collected:
            step = {"block_id": event["chosen_block"], "candidate_count": event["candidate_count"],
                    "candidate_rank": event["candidate_rank"],
                    "tokens": len(event["deleted_positions"]), "k_score": event["key_rms_chosen"],
                    "k_score_range": (event["key_rms_max"]-event["key_rms_min"] if event["key_rms_min"] is not None else None),
                    "k_score_std": event["key_rms_std"], "features_skipped": event["features_skipped"]}
            if self.record_candidates:
                step["candidate_blocks"] = event["candidate_blocks"]
                if "candidate_k_scores" in event: step["candidate_k_scores"] = event["candidate_k_scores"]
            steps.append(step)
        selection = sum(e["policy_ms"] for e in collected) + probe_ms
        compaction = sum(e["compaction_ms"] for e in collected)
        self.policy_ms += selection
        self.compaction_ms += compaction
        if self.method == "rl": self.policy_calls += len(collected)
        self.events.append({"chunk_index": chunk_index, "boundary": boundary, "capacity": cap, "delta": delta,
                            "resident_before": before, "resident_after": len(self.pos), "steps": steps,
                            "selection_ms": selection, "compaction_ms": compaction})
        if len(self.pos) > cap: raise RuntimeError("Capacity still exceeded after eviction")

    # ------------------------------------------------------------ episode
    def run(self, tokenizer):
        case = self.case
        dev = self.device
        if dev.type == "cuda":
            _sync()
            torch.cuda.reset_peak_memory_stats(dev)
        start = time.perf_counter()
        base_gpu_bytes = torch.cuda.memory_allocated(dev) if dev.type == "cuda" else None
        prefix = case["prefix_ids"]
        trace = []
        nextpos = 0
        peak_tokens = peak_bytes = transient_tokens = transient_bytes = 0
        prev_cap = self.caps[0] if self.constrained else None
        out = None
        chunks = self.capacity_plan or [{"start": n, "end": min(n+CHUNK_TOKENS,len(prefix))} for n in range(0,len(prefix),CHUNK_TOKENS)]
        for i, chunk in enumerate(chunks):
            ids = torch.tensor(prefix[chunk["start"]:chunk["end"]], device=dev)
            cap = self.caps[i] if self.constrained else None
            delta = cap - prev_cap if self.constrained else 0
            if self.constrained:
                self.enforce(cap, delta, i, "before_append")
            before = len(self.pos)
            out, self.pos = self._forward(ids, torch.arange(nextpos, nextpos + len(ids), device=dev), "prefix")
            nextpos += len(ids)
            transient_tokens = max(transient_tokens, len(self.pos))
            transient_bytes = max(transient_bytes, cache_bytes(self.cache))
            if self.constrained:
                self.enforce(cap, delta, i, "after_append")
            if self.deleted.intersection(self.pos.tolist()):
                raise RuntimeError("Deleted position resurrected")
            kv = cache_bytes(self.cache)
            peak_tokens, peak_bytes = max(peak_tokens, len(self.pos)), max(peak_bytes, kv)
            trace.append({"chunk_index": i, "chunk_tokens": len(ids), "capacity": cap,
                          "resident_tokens_before_append": before,
                          "resident_tokens_after_append": len(self.pos), "resident_kv_bytes": kv})
            if self.constrained:
                prev_cap = cap
        # ---- prefix freeze
        self.frozen = True
        kept = self.pos.tolist()
        at_query, at_query_bytes = len(self.pos), cache_bytes(self.cache)
        calls_at_freeze, events_at_freeze = self.policy_calls, len(self.events)
        # The protocol feeds the whole question in one forward pass. query_chunk_tokens is a
        # diagnostic only (the T1 runtime feeds 32-token pieces); it never changes eviction.
        step_q = self.query_chunk_tokens or len(case["query_ids"])
        for q0 in range(0, len(case["query_ids"]), step_q):
            query = torch.tensor(case["query_ids"][q0:q0 + step_q], device=dev)
            out, self.pos = self._forward(query, torch.arange(nextpos, nextpos + len(query), device=dev), "answer")
            nextpos += len(query)
        peak_tokens, peak_bytes = max(peak_tokens, len(self.pos)), max(peak_bytes, cache_bytes(self.cache))
        stop = set(case["decode"]["stop_token_ids"])
        emitted, written, reason = [], 0, "length"
        for step in range(case["decode"]["max_new_tokens"]):
            token = int(out.logits[0, -1].argmax())
            emitted.append(token)
            if token in stop:
                reason = "stop_token"
                break
            if step + 1 == case["decode"]["max_new_tokens"]:
                break
            out, self.pos = self._forward(torch.tensor([token], device=dev), torch.tensor([nextpos], device=dev), "answer")
            nextpos += 1
            written += 1
            peak_tokens, peak_bytes = max(peak_tokens, len(self.pos)), max(peak_bytes, cache_bytes(self.cache))
        _sync()
        total_ms = (time.perf_counter() - start) * 1000
        if self.policy_calls != calls_at_freeze or len(self.events) != events_at_freeze:
            raise RuntimeError("Policy call or eviction after the prefix freeze")
        if not set(kept).issubset(set(self.pos.tolist())) or self.deleted.intersection(self.pos.tolist()):
            raise RuntimeError("Frozen prefix changed during question or decoding")
        return {
            "runtime_version": RUNTIME_VERSION,
            "case_id": case["case_id"], "task_id": case["task_id"], "split": case["split"],
            "prompt_version": case["prompt_version"], "schedule_id": self.schedule_id if self.constrained else None,
            "method_id": self.method, "status": "ok",
            "prediction_raw": tokenizer.decode(emitted, skip_special_tokens=True),
            "generated_token_ids": emitted, "stop_reason": reason,
            "generated_tokens": len(emitted), "generated_tokens_written_to_kv": written,
            "prefix_trace": trace,
            "nominal_prefix_budget": sum(t["chunk_tokens"] * t["capacity"] for t in trace) if self.constrained else None,
            "token_weighted_prefix_occupancy": sum(t["chunk_tokens"] * t["resident_tokens_after_append"] for t in trace),
            "resident_tokens_at_query": at_query, "resident_kv_bytes_at_query": at_query_bytes,
            "peak_resident_tokens": peak_tokens, "peak_resident_kv_bytes": peak_bytes,
            "peak_transient_append_tokens": transient_tokens, "peak_transient_append_kv_bytes": transient_bytes,
            "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(dev) if dev.type == "cuda" else None,
            "base_gpu_allocated_bytes": base_gpu_bytes,
            "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(dev) if dev.type == "cuda" else None,
            "timings_ms": {"policy": self.policy_ms, "compaction": self.compaction_ms, "total": total_ms,
                           "forward_prefix": self.forward_ms["prefix"], "forward_answer": self.forward_ms["answer"]},
            "forward_timing_synchronized": self.profile,
            "policy_calls": self.policy_calls, "policy_calls_after_prefix": self.policy_calls - calls_at_freeze,
            "evictions_after_prefix": len(self.events) - events_at_freeze,
            "eviction_events": self.events, "evicted_blocks": sum(len(e["steps"]) for e in self.events),
            "prefix_kept_positions": kept, "deleted_positions_count": len(self.deleted),
            "no_resurrection": True, "baseline_seed": BASELINE_SEED if self.method == "random" else None,
            "random_case_seed": self.seed, "context_hash": context_hash(prefix),
            "block_scores_hash": obj_hash(self.block_scores) if self.block_scores is not None else None,
            "privileged_labels_used": self.method == "oracle",
        }


def run_episode(model, tokenizer, case, schedule_id, method, policy=None, record_candidates=False,
                query_chunk_tokens=None, forward_fn=None, profile=False, capacity_plan=None, block_scores=None):
    return Episode(model, case, schedule_id, method, policy, record_candidates=record_candidates,
                   query_chunk_tokens=query_chunk_tokens, forward_fn=forward_fn,
                   profile=profile, capacity_plan=capacity_plan, block_scores=block_scores).run(tokenizer)
