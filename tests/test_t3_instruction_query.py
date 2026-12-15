"""CPU checks for the exploratory instruction-as-query baseline with a tiny random Qwen3."""
import copy
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
transformers = pytest.importorskip("transformers")
from transformers import DynamicCache, Qwen3Config, Qwen3ForCausalLM  # noqa: E402

from t3.instruction_query import PROBE_TOKENS, keep_scores  # noqa: E402
from t3.runtime import Episode  # noqa: E402


def cpu_forward(model, ids, cache, old_positions, new_positions):
    keypos = torch.cat([old_positions, new_positions])
    allow = keypos[None, :] <= new_positions[:, None]
    mask = torch.zeros(allow.shape).masked_fill(~allow, torch.finfo(torch.float32).min)[None, None]
    with torch.no_grad():
        out = model(input_ids=ids[None], past_key_values=cache, position_ids=new_positions[None],
                    cache_position=new_positions, attention_mask=mask, use_cache=True)
    return out, keypos


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    config = Qwen3Config(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=2048,
                         attn_implementation="sdpa")
    return Qwen3ForCausalLM(config).eval()


def case(n=1024):
    g = torch.Generator().manual_seed(1)
    return {"case_id": "toy-1", "task_id": "toy", "split": "validation", "prompt_version": "toy",
            "prefix_ids": torch.randint(0, 128, (n,), generator=g).tolist(), "query_ids": [5, 6, 7],
            "decode": {"max_new_tokens": 3, "stop_token_ids": [0]}}


def prefill(model, ids, keep):
    cache = DynamicCache()
    pos = torch.empty(0, dtype=torch.long)
    _, pos = cpu_forward(model, torch.tensor(ids), cache, pos, torch.arange(len(ids)))
    keep = torch.tensor(keep)
    for layer in cache.layers:
        layer.keys, layer.values = layer.keys[:, :, keep].contiguous(), layer.values[:, :, keep].contiguous()
    return cache, pos[keep]


def test_scores_match_eager_attention_and_cache_is_restored(model):
    ids = case(256)["prefix_ids"][:256]
    keep = list(range(0, 64)) + list(range(96, 256))       # a compacted cache with a gap
    cache, pos = prefill(model, ids, keep)
    before = [(l.keys.clone(), l.values.clone()) for l in cache.layers]
    scores = keep_scores(model, cache, pos, ids, cpu_forward, 16)
    for (k, v), layer in zip(before, cache.layers):
        assert torch.equal(k, layer.keys) and torch.equal(v, layer.values)
    assert model.config._attn_implementation == "sdpa"

    ref_cache = copy.deepcopy(cache)
    model.config._attn_implementation = "eager"
    try:
        start = int(pos.max()) + 1
        new = torch.arange(start, start + PROBE_TOKENS)
        keypos = torch.cat([pos, new])
        allow = keypos[None, :] <= new[:, None]
        mask = torch.zeros(allow.shape).masked_fill(~allow, torch.finfo(torch.float32).min)[None, None]
        with torch.no_grad():
            out = model(input_ids=torch.tensor(ids[:PROBE_TOKENS])[None], past_key_values=ref_cache,
                        position_ids=new[None], cache_position=new, attention_mask=mask, output_attentions=True)
    finally:
        model.config._attn_implementation = "sdpa"
    mass = sum(a[0, :, :, :len(pos)].mean(dim=(0, 1)) for a in out.attentions)
    expected = torch.zeros(16, dtype=torch.float64).index_add_(0, pos // 16, mass.double())
    assert torch.allclose(torch.tensor(scores, dtype=torch.float64), expected, atol=1e-5)
    assert scores[4] == scores[5] == 0.0                      # evicted blocks score nothing


def test_episode_respects_capacity_and_freeze(model):
    row = Episode(model, case(), "early_drop", "instruction_query", forward_fn=cpu_forward).run(
        type("Tok", (), {"decode": staticmethod(lambda ids, skip_special_tokens=True: "x")})())
    assert row["status"] == "ok" and row["evictions_after_prefix"] == 0 and row["policy_calls_after_prefix"] == 0
    for t in row["prefix_trace"]:
        assert t["resident_tokens_after_append"] <= t["capacity"]
    assert row["evicted_blocks"] > 0 and not row["privileged_labels_used"]
    assert model.config._attn_implementation == "sdpa"
