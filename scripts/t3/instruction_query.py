"""Instruction-as-query keep scores (training-free, validation-only exploratory method).

Observation: the prefix-only protocol freezes eviction before the question arrives, so every constrained
method has to guess which blocks will matter. When the prefix opens with a task instruction (Task P:
"You will be asked for the code of one ACTIVE record"), that instruction is the best available stand-in for
the future question. This method uses the frozen LLM's own attention as the relevance signal:

1. At each enforcement that must evict, re-read the first ``PROBE_TOKENS`` prefix tokens (the instruction)
   as a probe placed after the newest resident position.
2. Record, for every layer, the softmax attention mass that the probe queries put on each resident key,
   averaged over heads and probe queries, and sum over layers.
3. A block's keep score is the summed mass of its resident tokens. Evict the lowest-scoring eligible block
   (``t2.eviction`` mode ``scores``; ties go to the oldest block).
4. Remove the probe's K/V from the cache. The probe never sees the question, labels or block kinds.

The probe is the first 48 prefix tokens for every task: a fixed rule ("the instruction comes first"), not
a task-specific feature. It changes nothing in the frozen protocol, the other methods or any final result.
"""
import contextlib

import torch
from transformers import AttentionInterface
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, AttentionMaskInterface

from .common import BLOCK_TOKENS

METHOD = "instruction_query"
VERSION = "t3-instruction-query-v1"
PROBE_TOKENS = 48
IMPLEMENTATION = "r1_instruction_probe"

_STATE = {"active": False, "resident": 0, "mass": None}


def _probe_attention(module, query, key, value, attention_mask, **kwargs):
    if _STATE["active"]:
        n = _STATE["resident"]
        groups = query.shape[1] // key.shape[1]
        keys = key.repeat_interleave(groups, dim=1).float()
        scaling = kwargs.get("scaling") or module.scaling
        logits = query.float() @ keys.transpose(-1, -2) * scaling
        if attention_mask is not None:
            logits = logits + attention_mask[..., -keys.shape[2]:].float()
        probs = logits.softmax(-1)[..., :n]                  # mass on resident (pre-probe) keys only
        layer = probs.mean(dim=(0, 1, 2))                     # average over batch, heads and probe queries
        _STATE["mass"] = layer if _STATE["mass"] is None else _STATE["mass"] + layer
    return sdpa_attention_forward(module, query, key, value, attention_mask, **kwargs)


AttentionInterface.register(IMPLEMENTATION, _probe_attention)
AttentionMaskInterface.register(IMPLEMENTATION, ALL_MASK_ATTENTION_FUNCTIONS["sdpa"])


@contextlib.contextmanager
def probing(model, resident):
    """Route attention through the probe for one forward pass, then restore the original implementation."""
    configs = {id(c): c for c in [model.config, getattr(model.config, "text_config", None)] if c is not None}
    saved = {k: c._attn_implementation for k, c in configs.items()}
    _STATE.update(active=True, resident=resident, mass=None)
    try:
        for c in configs.values():
            c._attn_implementation = IMPLEMENTATION
        yield _STATE
    finally:
        for k, c in configs.items():
            c._attn_implementation = saved[k]
        _STATE["active"] = False


def keep_scores(model, cache, pos, prefix_ids, forward_fn, blocks):
    """Per-original-block keep scores for the resident cache; the cache is returned to its input length."""
    resident = len(pos)
    device = pos.device
    probe = torch.tensor(prefix_ids[:PROBE_TOKENS], device=device)
    start = int(pos.max()) + 1
    with torch.no_grad(), probing(model, resident) as state:
        forward_fn(model, probe, cache, pos, torch.arange(start, start + len(probe), device=device))
        mass = state["mass"]
    cache.crop(resident)
    if mass is None or mass.shape[0] != resident:
        raise RuntimeError("Instruction probe did not record attention for every resident token")
    if any(layer.keys.shape[2] != resident for layer in cache.layers):
        raise RuntimeError("Instruction probe left K/V in the cache")
    scores = torch.zeros(blocks, dtype=torch.float64)
    scores.index_add_(0, (pos // BLOCK_TOKENS).cpu(), mass.double().cpu())
    return scores.tolist()
