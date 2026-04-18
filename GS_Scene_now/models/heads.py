"""Prediction heads for Gaussian attributes."""

from typing import Dict, Optional

import torch
import torch.nn as nn


class PredictionHeads(nn.Module):
    """Decode transformer features into Gaussian attributes."""

    def __init__(
        self,
        dim: int = 128,
        semantic_dim: int = 20,
        opacity_init_bias: float = -0.3,
    ) -> None:
        super().__init__()
        self.opacity_init_bias = float(opacity_init_bias)

        self.head_xyz = nn.Linear(dim, 3)
        self.head_rot = nn.Linear(dim, 6)
        self.head_scale = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(inplace=True),
            nn.Linear(dim, 3),
        )
        self.head_opacity = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(inplace=True),
            nn.Linear(dim, 1),
        )
        self.head_sem = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(inplace=True),
            nn.Linear(dim, semantic_dim),
        )
        self.head_conf = nn.Linear(dim, 1)

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.constant_(self.head_opacity[-1].bias, self.opacity_init_bias)
        nn.init.constant_(self.head_scale[-1].bias, 0.35)
        nn.init.normal_(self.head_rot.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.head_rot.bias)

    def forward(
        self,
        features: torch.Tensor,
        memory: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        xyz = self.head_xyz(features)
        rot = self.head_rot(features)
        scale = self.head_scale(features)
        opacity = self.head_opacity(features)

        if memory is not None:
            sem = self.head_sem(features + memory.expand(-1, features.shape[1], -1))
        else:
            sem = self.head_sem(features)

        conf = self.head_conf(features)
        return {
            "xyz": xyz,
            "rot": rot,
            "scale": scale,
            "opacity": opacity,
            "sem": sem,
            "conf": conf,
        }
