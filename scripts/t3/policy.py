"""Load legacy, canonical prefix-v2, or content-aware prefix-v3 checkpoints.

Native schemas delegate validation to their versioned T2 loaders. All loads use
weights_only=True; the T1 adapter additionally rejects withdrawn legacy models.
"""

import hashlib
from pathlib import Path

import torch
from torch import nn

from .runtime import RL_FEATURES

SUPPORTED = {"r1-t2-policy-v1"}


class BlockScorer(nn.Module):
    def __init__(self, mask):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(9, 32), nn.Tanh(), nn.Linear(32, 1))
        self.register_buffer("feature_mask", mask)

    def forward(self, features):
        if features.shape[-1] != len(RL_FEATURES):
            raise ValueError("Expected nine candidate-block features")
        return self.net(features * self.feature_mask).squeeze(-1)


def load_checkpoint(path, device="cuda"):
    path = Path(path)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("schema_version") == "t2-t3-prefix-v3":
        from t2v3.training import load_policy
        model, payload = load_policy(path, device)
        config = payload["config"]
        model.expected_precision = config["precision"]
        return model, {"checkpoint_id": config["run_id"]+"-"+path.stem,
            "training_setting": config["regime"], "policy_seed": config["policy_seed"],
            "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "schema": payload["schema_version"], "precision": config["precision"],
            "completed_updates": payload["completed_updates"], "stage": config["stage"]}
    if payload.get("schema_version") == "t2-t3-prefix-v2":
        from t2v2.training import load_policy
        model, payload = load_policy(path, device)
        config = payload["config"]
        model.history_features = config["history_features"]
        model.expected_precision = config["precision"]
        model.action_diagnostics = None
        return model, {"checkpoint_id": config["run_id"]+"-"+path.stem,
            "training_setting": config["regime"], "policy_seed": config["policy_seed"],
            "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "schema": payload["schema_version"], "precision": config["precision"],
            "completed_updates": payload["completed_updates"], "stage": config["stage"]}
    if payload.get("schema") not in SUPPORTED or payload.get("features") != RL_FEATURES:
        raise ValueError(f"Unsupported checkpoint schema or feature order: {path}")
    state = payload["policy"]
    mask = state.get("feature_mask", torch.ones(9))
    model = BlockScorer(mask.clone())
    model.load_state_dict(state, strict=True)
    config = payload.get("config", {})
    info = {"checkpoint_id": path.stem, "training_setting": config.get("setting") or config.get("training_setting")
            or config.get("regime"), "policy_seed": config.get("policy_seed") or config.get("seed"),
            "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "schema": payload["schema"]}
    return model.to(device).eval(), info
