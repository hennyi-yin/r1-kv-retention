"""Scored Task P baselines: eviction order, prior fitting and runtime guards (CPU only)."""
import random
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from t2.eviction import evict  # noqa: E402
from t2v3.cpu_backend import FixtureCache, fixture_forward  # noqa: E402
from t3.baselines import BLOCKS, block_scores, fit_position_prior, oracle_scores  # noqa: E402
from t3.runtime import Episode  # noqa: E402


def filled_cache(tokens):
    cache = FixtureCache()
    _, pos = fixture_forward(None, torch.arange(100, 100 + tokens), cache, torch.empty(0, dtype=torch.long),
                             torch.arange(tokens))
    return cache, pos


def dropped_blocks(scores, tokens=256, capacity=192):
    cache, pos = filled_cache(tokens)
    kept, _, _, dropped = evict(cache, pos, capacity, "scores", scores, False, random.Random(0), 0)
    assert len(kept) <= capacity and cache.layers[0].keys.shape[2] == len(kept)
    return sorted({p // 16 for p in dropped})


def test_scores_mode_evicts_lowest_eligible_blocks_oldest_first_on_ties():
    scores = [1.0] * 16
    scores[0] = scores[14] = -5.0  # block 0 holds the sink and block 14 the recent window: both protected
    scores[9], scores[4] = 0.1, 0.2
    assert dropped_blocks(scores) == [1, 2, 4, 9]  # 9 and 4 lowest, then the two oldest of the tied rest
    assert dropped_blocks([0.0] * 16) == [1, 2, 3, 4]  # all tied: same order as sink_recent


def test_oracle_keeps_active_blocks():
    kinds = ["header"] * 3 + ["noise", "active"] * 6 + ["archived"]
    scores = oracle_scores({"block_kinds": kinds + ["noise"] * (BLOCKS - len(kinds))})
    dropped = dropped_blocks(scores[:16])
    assert all(kinds[b] != "active" for b in dropped)


def test_position_prior_uses_train_weights_only():
    label = {"split": "train", "askable_spans": [[48 + 5, 48 + 9], [160, 164]], "askable_weights": [0.75, 0.25]}
    prior = fit_position_prior([label, {**label, "askable_weights": [0.25, 0.75]}])
    assert prior["scores"][3] == 0.5 and prior["scores"][10] == 0.5 and sum(prior["scores"]) == 1
    assert block_scores("position_prior", None, prior) == prior["scores"]
    with pytest.raises(ValueError):
        fit_position_prior([{**label, "split": "validation"}])
    with pytest.raises(ValueError):
        block_scores("position_prior", None, {**prior, "scores": [0.0] * BLOCKS})  # hash no longer matches


def test_runtime_requires_scores_exactly_for_scored_methods():
    model = torch.nn.Linear(1, 1)
    case = {"case_id": "x", "prefix_ids": [1] * 1024}
    with pytest.raises(ValueError):
        Episode(model, case, "fixed_256", "oracle")
    with pytest.raises(ValueError):
        Episode(model, case, "fixed_256", "sink_recent", block_scores=[0.0] * BLOCKS)
    with pytest.raises(ValueError):
        Episode(model, case, "fixed_256", "position_prior", block_scores=[0.0] * 10)
    assert Episode(model, case, "fixed_256", "oracle", block_scores=[0.0] * BLOCKS).block_scores == [0.0] * BLOCKS
