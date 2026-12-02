"""1730 trainable parameters; content projection is a frozen checkpoint buffer."""
import math
import torch
from torch import nn

from .features import PROJECTION_SEED, fixed_projection, normalize_candidates, raw_features


class RetainerV3(nn.Module):
    def __init__(self, value_dim=128, projection_seed=PROJECTION_SEED, layer_index=14,
                 content_features=True, history_features=True):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(25, 64), nn.Tanh(), nn.Linear(64, 1))
        self.log_tau = nn.Parameter(torch.zeros(()))
        self.register_buffer("content_projection", fixed_projection(value_dim, projection_seed))
        self.layer_index = layer_index
        self.content_features = content_features
        self.history_features = history_features
        self.action_diagnostics = None

    @property
    def temperature(self):
        return self.log_tau.clamp(-4, 2).exp()

    def constrain_temperature(self):
        with torch.no_grad():
            self.log_tau.clamp_(-4, 2)

    def raw_block_features(self, cache, positions, capacity, delta, layout=None):
        return raw_features(cache, positions, capacity, delta, self.content_projection, self.layer_index, layout)

    def normalize_candidates(self, features):
        return normalize_candidates(features, self.content_features, self.history_features)

    def forward(self, features):
        if features.ndim != 2 or features.shape[1] != 25 or not torch.isfinite(features).all():
            raise ValueError("Finite [eligible_blocks,25] features required")
        features=features.float()
        if not self.content_features or not self.history_features:
            features=features.clone()
            if not self.content_features:features[:,9:]=0
            if not self.history_features:features[:,5]=0
        result = self.net(features).squeeze(-1)/self.temperature
        if not torch.isfinite(result).all():
            raise ValueError("Nonfinite policy logits")
        return result
