"""Explicit checkpoint-family adapters; never reinterpret training provenance."""
from pathlib import Path

import torch
from t2_policy import load_policy as load_cuda_policy
from t2.policy import Retainer
from t2.protocol import digest
from t2v2.contract import validate


class MaskedRemotePolicy(Retainer):
    def __init__(self, history_features):
        super().__init__()
        mask = torch.ones(9)
        if not history_features:
            mask[5] = 0
        self.register_buffer("feature_mask", mask)
        self.action_diagnostics = None

    def forward(self, features):
        return super().forward(features*self.feature_mask)


def load_checkpoint(path, precision, device="cuda"):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("schema") == "r1-t2-policy-v1":
        if precision != "bf16":
            raise ValueError("BF16 study checkpoints require a separate declared precision-transfer study for FP16")
        policy, payload = load_cuda_policy(path, device)
        cfg = payload["config"]
        family = payload["schema"]
        training_setting = cfg["training_setting"]
        seed = cfg["policy_seed"]
    elif payload.get("schema_version") == "t2-t3-prefix-v2":
        cfg = validate(payload["config"])
        if digest(cfg) != payload["config_sha256"] or cfg["precision"] != precision:
            raise ValueError("Remote checkpoint config or precision mismatch")
        policy = MaskedRemotePolicy(cfg["history_features"])
        policy.net.load_state_dict({k.removeprefix("net."): v for k, v in payload["policy"].items()}, strict=True)
        policy = policy.to(device).eval()
        family, training_setting, seed = payload["schema_version"], cfg["regime"], cfg["policy_seed"]
    else:
        raise ValueError("Unsupported or legacy checkpoint schema")
    if not all(torch.isfinite(p).all() for p in policy.parameters()):
        raise ValueError("Nonfinite policy parameters")
    return policy, {"checkpoint_family": family, "training_setting": training_setting,
                    "policy_seed": seed, "config": cfg}
