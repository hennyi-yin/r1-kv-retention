"""T2 integration bridge until T1 supplies its shared runtime.

Policy sees only cached-block features, never the query, labels or evidence span.
Conforms to the prefix-only decision boundary proposed on origin/T3 at 9a0e721.
"""

import hashlib
import math
import random
import re
import time
from dataclasses import dataclass

import torch
from torch.distributions import Categorical
from transformers import DynamicCache
from r1_feasibility import cache_bytes, compact, forward

PROMPT_VERSION = "t2-synthetic-v1-nonthinking-codecue"
BOUNDARY = "prefix-only-v1"


def strict_code_reward(prediction, gold_aliases):
    text = prediction.strip()
    return float(re.fullmatch(r"[0-9]{4}", text) is not None and text in gold_aliases)


def schedule_for(setting, index):
    if setting == "fixed":
        return "fixed_448"
    if setting == "episode_random":
        return "fixed_384" if index % 2 == 0 else "fixed_512"
    if setting == "shock":
        return "train_drop_5" if index % 2 == 0 else "train_drop_7"
    raise ValueError(setting)


def capacities(schedule_id, n_tokens=1024, chunk_size=64):
    if n_tokens != 1024 or chunk_size != 64:
        raise ValueError("Declared schedules require a 1024-token prefix in 64-token chunks")
    if schedule_id.startswith("fixed_"):
        cap = int(schedule_id.split("_")[-1])
        if cap not in (256, 384, 448, 512):
            raise ValueError("Unsupported capacity")
        return [cap] * 16
    starts = {"train_drop_5": 5, "train_drop_7": 7, "early_drop": 6, "late_drop": 10}
    if schedule_id not in starts:
        raise ValueError(schedule_id)
    start = starts[schedule_id]
    return [256 if start <= i < start + 4 else 512 for i in range(16)]


@dataclass
class Case:
    case_id: str
    task_id: str
    split: str
    prefix_ids: list
    query_ids: list
    decode: dict


def make_case(tokenizer, seed, split):
    """Independent contexts, balanced target thirds; exact 1024-token prefix."""
    rng = random.Random(seed)
    labels = rng.sample(range(100, 999), 44)
    values = rng.sample(range(1000, 9999), 44)
    records = [f"Record {k}: the stored code is {v}. This record is confirmed.\n"
               for k, v in zip(labels, values)]
    text = ("Read the records. Later answer one question with exactly four digits.\n"
            + "".join(records))
    # The prefix ends at a stable single-token neutral separator. The entire
    # prompt is re-tokenized below and checked, avoiding a split-token boundary.
    rendered = tokenizer.apply_chat_template([{"role": "user", "content": text}],
                                             tokenize=False, add_generation_prompt=False)
    end = "<|im_end|>\n"
    if not rendered.endswith(end):
        raise ValueError("Unexpected pinned chat template")
    prefix_text = rendered[:-len(end)]
    prefix_ids = tokenizer.encode(prefix_text, add_special_tokens=False)
    pad = tokenizer.encode(" .", add_special_tokens=False)
    if len(pad) != 1 or len(prefix_ids) >= 1024:
        raise ValueError("Synthetic task no longer fits declared prefix")
    # Leave two neutral tokens after the frozen prefix boundary so a tokenizer
    # merge at the question separator cannot change the streamed 1024 tokens.
    prefix_ids += pad * (1026 - len(prefix_ids))
    prefix_text = tokenizer.decode(prefix_ids)
    # Target selection takes place after context construction and is never a feature.
    stratum = (seed - (51000 if split == "train" else 52000)) % 3
    bounds = [(0, 15), (15, 29), (29, 44)]
    target = rng.randrange(*bounds[stratum])
    question = f"\nQuestion: What is the stored code for Record {labels[target]}? Return only the four digits."
    user_content = prefix_text.split("<|im_start|>user\n", 1)[1] + question
    complete = tokenizer.apply_chat_template([{"role": "user", "content": user_content}],
                                             tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False) + "Code:"
    full_ids = tokenizer.encode(complete, add_special_tokens=False)
    if full_ids[:1024] != prefix_ids[:1024]:
        raise ValueError("Prompt does not reproduce the non-thinking template exactly")
    evidence_prefix = prefix_text.index(str(values[target]), prefix_text.index(records[target]))
    # Verify the standalone evidence tokenization against the full prefix.
    start = len(tokenizer.encode(prefix_text[:evidence_prefix], add_special_tokens=False))
    code_ids = tokenizer.encode(str(values[target]), add_special_tokens=False)
    if prefix_ids[start:start + len(code_ids)] != code_ids:
        raise ValueError("Evidence token span mismatch")
    prefix_ids = full_ids[:1024]
    case = Case(f"syn-v1-{seed}", "synthetic_code", split, prefix_ids, full_ids[1024:],
                {"strategy": "greedy", "max_new_tokens": 12,
                 "stop_token_ids": sorted(set([tokenizer.eos_token_id, 151643, 151645]))})
    label = {"case_id": case.case_id, "task_id": case.task_id, "split": split,
             "gold_aliases": [str(values[target])], "evidence_token_span": [start, start+len(code_ids)],
             "position_stratum": ["first", "middle", "last"][stratum], "article_id": None,
             "context_hash": hashlib.sha256(bytes(str(prefix_ids), "utf-8")).hexdigest(),
             "prompt_version": PROMPT_VERSION}
    return case, label


def block_features(cache, positions, capacity, delta):
    """Eligibility exactly matches the T3 proposal; shared across methods."""
    group = positions // 16
    unique = group.unique(sorted=True)
    protected = (positions < 8) | (positions >= int(positions.max()) - 47)
    candidates = unique[~torch.isin(unique, group[protected])]
    if len(candidates) == 0:
        raise RuntimeError("No valid block at declared capacity")
    memberships = group[None, :] == candidates[:, None]
    weights = memberships.float()
    count = weights.sum(-1)
    k = cache.layers[-1].keys.float().square().mean((0, 1, 3)).sqrt()
    v = cache.layers[-1].values.float().square().mean((0, 1, 3)).sqrt()
    ones = torch.ones_like(count)
    features = torch.stack([
        (weights @ positions.float()) / count / max(int(positions.max()), 1),
        (weights @ k) / count / 10, (weights @ v) / count / 10,
        ones * len(positions) / 1024, ones * capacity / 1024,
        ones * delta / 1024, count / 16, candidates.float() / 128, ones], -1)
    return candidates, features.detach()


def run_episode(model, case, schedule_id, policy=None, training=False, method="rl",
                action_seed=0):
    """No labels accepted here. Caller scores only after generation has finished."""
    start = time.perf_counter()
    cap_list = capacities(schedule_id, len(case.prefix_ids))
    cache = DynamicCache()
    positions = torch.empty(0, dtype=torch.long, device="cuda")
    generator = torch.Generator(device="cuda").manual_seed(action_seed)
    random_rng = random.Random(action_seed)
    logps, entropies, normalized, kls, choices, trace = [], [], [], [], [], []
    deleted = set()
    previous_cap = 512
    calls = 0

    def evict(cap, delta):
        nonlocal positions, calls
        if len(positions) <= cap:
            return
        candidates, features = block_features(cache, positions, cap, delta)
        resident = len(positions)
        dropped_blocks = []
        # No forward occurs between decisions. K/V, block positions and protected
        # anchors are unchanged for survivors, so gather once after selecting all
        # blocks. Update occupancy before each conditional policy draw.
        while resident > cap:
            if not len(candidates):
                raise RuntimeError("No candidates left before meeting capacity")
            features = features.clone()
            features[:, 3] = resident / 1024
            if method == "rl":
                logits = policy(features)
                dist = Categorical(logits=logits)
                action = (torch.multinomial(dist.probs, 1, generator=generator)[0]
                          if training else logits.argmax())
                calls += 1
                if training:
                    logps.append(dist.log_prob(action))
                    entropies.append(dist.entropy())
                ent = float(dist.entropy().detach())
                norm = ent / math.log(len(candidates)) if len(candidates) > 1 else 1.0
                normalized.append(norm)
                kls.append(math.log(len(candidates)) - ent)
            elif method == "sink_recent":
                action = torch.tensor(0, device="cuda")
            elif method in ("k_norm", "k_norm_min_diag"):
                action = features[:, 1].argmax() if method == "k_norm" else features[:, 1].argmin()
            elif method == "random":
                action = torch.tensor(random_rng.randrange(len(candidates)), device="cuda")
            else:
                raise ValueError(method)
            chosen = candidates[int(action)]
            choices.append({"candidate_count": len(candidates), "candidate_rank": int(action),
                            "block_id": int(chosen), "capacity": cap, "delta": delta})
            dropped_blocks.append(int(chosen))
            resident -= int(round(float(features[int(action), 6]) * 16))
            remaining = torch.arange(len(candidates), device="cuda") != action
            candidates, features = candidates[remaining], features[remaining]
        drop_mask = torch.isin(positions // 16, torch.tensor(dropped_blocks, device="cuda"))
        deleted.update(positions[drop_mask].tolist())
        keep = (~drop_mask).nonzero().flatten()
        compact(cache, keep)
        positions = positions[keep]

    for chunk_idx, offset in enumerate(range(0, len(case.prefix_ids), 64)):
        cap = cap_list[chunk_idx]
        delta = cap - previous_cap
        if method != "full_cache":
            evict(cap, delta)
        before = len(positions)
        ids = torch.tensor(case.prefix_ids[offset:offset+64], device="cuda")
        out, positions = forward(model, ids, cache, positions,
                                 torch.arange(offset, offset+len(ids), device="cuda"))
        if method != "full_cache":
            evict(cap, delta)
        if deleted.intersection(positions.tolist()):
            raise RuntimeError("Deleted prefix positions reappeared")
        if method != "full_cache" and (before > cap or len(positions) > cap):
            raise RuntimeError("Persistent prefix capacity violation")
        trace.append({"position": offset+len(ids), "capacity": cap,
                      "before_forward_resident": before, "resident": len(positions),
                      "chunk_tokens": len(ids), "kv_bytes": cache_bytes(cache)})
        previous_cap = cap
    prefix_positions = positions.tolist()
    resident_at_query, bytes_at_query = len(positions), cache_bytes(cache)
    # Freeze the retained prefix: the hidden query and answer never influence eviction.
    nextpos = len(case.prefix_ids)
    query = torch.tensor(case.query_ids, device="cuda")
    out, positions = forward(model, query, cache, positions,
                             torch.arange(nextpos, nextpos+len(query), device="cuda"))
    nextpos += len(query)
    emitted, written = [], 0
    stop_reason = "length"
    peak = max([x["before_forward_resident"]+x["chunk_tokens"] for x in trace] + [len(positions)])
    for i in range(case.decode["max_new_tokens"]):
        token = int(out.logits[0, -1].argmax())
        emitted.append(token)
        if token in case.decode["stop_token_ids"]:
            stop_reason = "stop_token"
            break
        if i == case.decode["max_new_tokens"] - 1:
            break
        out, positions = forward(model, torch.tensor([token], device="cuda"), cache,
                                 positions, torch.tensor([nextpos], device="cuda"))
        nextpos += 1
        written += 1
        peak = max(peak, len(positions))
    row = {"case_id": case.case_id, "task_id": case.task_id, "split": case.split,
           "schedule_id": schedule_id, "method_id": method, "run_status": "success",
           "generated_token_ids": emitted, "generated_tokens": len(emitted),
           "generated_tokens_written_to_kv": written, "stop_reason": stop_reason,
           "prefix_trace": trace, "resident_tokens_at_query": resident_at_query,
           "resident_kv_bytes_at_query": bytes_at_query, "peak_resident_tokens": peak,
           "prefix_positions": prefix_positions, "no_resurrection": True,
           "policy_calls": calls, "policy_calls_after_prefix": 0, "evictions_after_prefix": 0,
           "eviction_count": len(choices), "choices": choices,
           "action_normalized_entropy": sum(normalized)/max(len(normalized), 1),
           "action_kl_to_uniform": sum(kls)/max(len(kls), 1),
           "nominal_budget": sum(64*c for c in cap_list),
           "realized_prefix_occupancy": sum(64*x["resident"] for x in trace),
           "seconds": time.perf_counter()-start}
    return row, (torch.stack(logps).sum() if logps else None), (torch.stack(entropies).mean() if entropies else None)
