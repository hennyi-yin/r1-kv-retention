"""Versioned block-scoring policy; independent of the task and cache runtime."""

from pathlib import Path
import torch
from torch import nn

FEATURES = ["relative_position", "key_rms_div10", "value_rms_div10",
            "resident_div1024", "capacity_div1024", "capacity_delta_div1024",
            "block_fraction", "block_index_div128", "constant"]
SCHEMA = "r1-t2-policy-v1"


class RetentionPolicy(nn.Module):
    def __init__(self, mask_capacity_delta=False):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(9, 32), nn.Tanh(), nn.Linear(32, 1))
        mask = torch.ones(9)
        if mask_capacity_delta:
            mask[5] = 0
        self.register_buffer("feature_mask", mask)

    def forward(self, features):
        if features.shape[-1] != len(FEATURES):
            raise ValueError("Expected nine candidate-block features")
        return self.net(features * self.feature_mask).squeeze(-1)


def save_policy(path, policy, config, extra=None):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"schema": SCHEMA, "features": FEATURES,
                "policy": {k: v.detach().cpu() for k, v in policy.state_dict().items()},
                "config": config, "extra": extra or {}}, path)


def load_policy(path, device="cpu"):
    payload = torch.load(path, map_location=device, weights_only=True)
    if payload.get("schema") != SCHEMA or payload.get("features") != FEATURES:
        raise ValueError("Unsupported checkpoint schema or feature order")
    model = RetentionPolicy(payload["config"].get("mask_capacity_delta", False)).to(device)
    model.load_state_dict(payload["policy"], strict=True)
    return model.eval(), payload
