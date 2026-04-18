"""Sky Gaussian module for infinite background."""
from __future__ import annotations

import math
from typing import Dict

import numpy as np
import torch
from torch import nn


def fibonacci_sphere(samples: int) -> np.ndarray:
    """Generate evenly distributed points on a unit sphere."""
    if samples <= 0:
        raise ValueError("samples must be a positive integer.")
    if samples == 1:
        return np.array([[0.0, 1.0, 0.0]], dtype=np.float32)

    points = np.zeros((samples, 3), dtype=np.float32)
    phi = math.pi * (3.0 - math.sqrt(5.0))

    for i in range(samples):
        y = 1.0 - (2.0 * i) / float(samples - 1)
        radius = math.sqrt(max(1.0 - y * y, 0.0))
        theta = phi * i
        points[i] = (math.cos(theta) * radius, y, math.sin(theta) * radius)

    return points


class SkyGaussian(nn.Module):
    """A large sky sphere with appearance conditioned on global features."""

    def __init__(
        self,
        num_points: int = 4096,
        radius: float = 200.0,
        sh_degree: int = 3,
        feature_dim: int = 128,
    ) -> None:
        super().__init__()
        self.radius = radius
        self.num_points = num_points
        self.d_sh = (sh_degree + 1) ** 2
        self.sh_dim = self.d_sh * 3

        directions = fibonacci_sphere(num_points)
        self.register_buffer(
            "directions",
            torch.tensor(directions, dtype=torch.float32),
        )

        self.register_buffer(
            "base_scale",
            torch.tensor([10.0, 10.0, 0.1], dtype=torch.float32).repeat(
                num_points, 1
            ),
        )
        self.register_buffer(
            "base_rot",
            torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32).repeat(
                num_points, 1
            ),
        )
        # 降低天空初始 opacity，让前景有机会学习
        # 原来 0.99 太高，前景被天空"吃掉"
        self.register_buffer(
            "base_opacity",
            torch.ones(num_points, 1, dtype=torch.float32) * 0.5,
        )
        self.register_buffer(
            "base_lifespan",
            torch.ones(num_points, 1, dtype=torch.float32) * 10000.0,
        )

        self.sky_mlp = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.ReLU(True),
            nn.Linear(256, 256),
            nn.ReLU(True),
            nn.Linear(256, self.sh_dim),
        )

    def forward(
        self,
        camera_center: torch.Tensor,
        global_feature: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Generate sky Gaussians for each batch."""
        if camera_center.dim() != 2 or camera_center.shape[-1] != 3:
            raise ValueError("camera_center must have shape [B, 3].")

        batch_size = global_feature.shape[0]
        xyz = (
            camera_center.unsqueeze(1)
            + self.directions.unsqueeze(0) * self.radius
        )

        global_sh = self.sky_mlp(global_feature)
        sh = global_sh.view(batch_size, 1, self.d_sh, 3).expand(
            -1, self.num_points, -1, -1
        )

        return {
            "xyz": xyz,
            "sh": sh,
            "opacity": self.base_opacity.expand(batch_size, -1, -1),
            "scale": self.base_scale.expand(batch_size, -1, -1),
            "rot": self.base_rot.expand(batch_size, -1, -1),
            "lifespan": self.base_lifespan.expand(batch_size, -1, -1),
        }
