"""Pilot-compatible 353-parameter scorer, without an LLM dependency."""
import torch
from torch import nn


class Retainer(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(9, 32), nn.Tanh(), nn.Linear(32, 1))
        self.action_diagnostics = []

    def forward(self, features):
        if features.ndim != 2 or features.shape[1] != 9:
            raise ValueError("Expected [candidate_blocks, 9]")
        if not torch.isfinite(features).all():
            raise ValueError("Nonfinite features")
        logits = self.net(features).squeeze(-1)
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite policy logits")
        return logits
