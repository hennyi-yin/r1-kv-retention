"""Prefix-only value-content features with checkpointed fixed random projection."""
import math
import torch

from t2.block_ops import block_layout, legacy_features, segment_mean, segment_max
from t2.protocol import FEATURES as OLD_FEATURES

FEATURES = OLD_FEATURES + [f"value_content_{i:02d}" for i in range(16)]
PER_CANDIDATE = [0, 1, 2, 6, 7] + list(range(9, 25))
PROJECTION_SEED = 20261202


def fixed_projection(value_dim=128, seed=PROJECTION_SEED):
    if type(value_dim) is not int or value_dim < 1:
        raise ValueError("Positive value dimension required")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(2*value_dim, 16, generator=generator)/math.sqrt(2*value_dim)


def raw_features(cache, positions, capacity, delta, projection, layer_index=14, layout=None):
    layout = layout or block_layout(positions)
    if not 0 <= layer_index < len(cache.layers):
        raise ValueError("Configured content layer is unavailable")
    with torch.no_grad():
        values = cache.layers[layer_index].values.detach().float()
        if values.ndim != 4 or values.shape[0] != 1 or values.shape[2] != len(positions):
            raise ValueError("Content cache must be [1, heads, resident_tokens, head_dim]")
        if projection.shape != (2*values.shape[-1], 16) or projection.device != values.device:
            raise ValueError("Projection/cache dimension or device mismatch")
        tokens = values.mean(dim=1)[0]
        pooled = torch.cat([segment_mean(tokens, layout), segment_max(tokens, layout)], dim=1)
        content = pooled @ projection.float()
        result = torch.cat([legacy_features(cache, positions, capacity, delta, layout), content], dim=1)
        if not torch.isfinite(result).all():
            raise ValueError("Nonfinite resident-cache features")
        return result.detach()


def normalize_candidates(features, content_enabled=True, history_enabled=True, eps=1e-6):
    if features.ndim != 2 or features.shape[1] != 25 or not len(features):
        raise ValueError("Expected nonempty [eligible_blocks,25] features")
    with torch.no_grad():
        result = features.detach().float().clone()
        values = result[:, PER_CANDIDATE]
        mean = values.mean(dim=0, keepdim=True)
        std = (values-mean).square().mean(dim=0, keepdim=True).sqrt().clamp_min(eps)
        result[:, PER_CANDIDATE] = (values-mean)/std
        # Occupancy, current capacity/delta and bias are shared state: never z-score them away.
        if not content_enabled:
            result[:, 9:] = 0
        if not history_enabled:
            result[:, 5] = 0
        if not torch.isfinite(result).all():
            raise ValueError("Nonfinite normalized features")
        return result
