"""Multi-source Gaussian color prediction head."""

from __future__ import annotations

import torch
import torch.nn as nn

_CHUNK_N = 128


class ColorHead(nn.Module):
    """Fuse voxel/image/color-prior signals to predict RGB logits."""

    def __init__(
        self,
        voxel_dim: int = 128,
        img_dim: int = 1024,
        hidden_dim: int = 256,
        num_layers: int = 3,
        chunk_n: int = _CHUNK_N,
        delta_max: float = 1.25,
    ):
        super().__init__()
        self.chunk_n = chunk_n
        self.delta_max = float(delta_max)

        self.img_proj = nn.Sequential(
            nn.Linear(img_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

        self.rgb_enc = nn.Sequential(
            nn.Linear(3, 32),
            nn.GELU(),
        )

        self.vis_gate = nn.Sequential(
            nn.Linear(1, 32),
            nn.Sigmoid(),
        )

        total_dim = voxel_dim + hidden_dim + 32 + 32 + 1
        layers = []
        in_dim = total_dim
        for i in range(num_layers):
            out_dim = hidden_dim if i < num_layers - 1 else 3
            layers.append(nn.Linear(in_dim, out_dim))
            if i < num_layers - 1:
                layers.append(nn.LayerNorm(out_dim))
                layers.append(nn.GELU())
            in_dim = out_dim
        self.fusion_mlp = nn.Sequential(*layers)

        nn.init.zeros_(self.fusion_mlp[-1].bias)
        nn.init.normal_(self.fusion_mlp[-1].weight, std=0.01)

        # Keep a moderately open residual gate at initialization.
        self.residual_gate = nn.Parameter(torch.tensor(0.5))

    @staticmethod
    def _safe_logit(x: torch.Tensor, eps: float = 0.01) -> torch.Tensor:
        """Numerically stable logit for RGB in [0, 1]."""
        x = x.clamp(eps, 1.0 - eps)
        return torch.log(x / (1.0 - x))

    def _forward_chunk(
        self,
        voxel_features: torch.Tensor,
        img_features: torch.Tensor,
        sampled_rgb: torch.Tensor,
        obs_visibility_mask: torch.Tensor,
        prior_confidence_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Forward one chunk to limit peak activation memory."""
        img_feat = self.img_proj(img_features)
        rgb_feat = self.rgb_enc(sampled_rgb) * prior_confidence_mask
        vis_feat = self.vis_gate(obs_visibility_mask)
        fused = torch.cat(
            [voxel_features, img_feat, rgb_feat, vis_feat, prior_confidence_mask],
            dim=-1,
        )
        mlp_out = self.fusion_mlp(fused)

        gate = torch.sigmoid(self.residual_gate)
        prior_logit = self._safe_logit(sampled_rgb)
        prior_rgb = torch.sigmoid(
            prior_logit + gate * torch.tanh(mlp_out) * self.delta_max
        ).clamp(0.01, 0.99)
        free_rgb = torch.clamp(torch.sigmoid(mlp_out), 0.01, 0.99)
        prior_mix = torch.sigmoid((prior_confidence_mask - 0.6) / 0.1)
        pred_rgb = (1.0 - prior_mix) * free_rgb + prior_mix * prior_rgb
        return self._safe_logit(pred_rgb)

    def forward(
        self,
        voxel_features: torch.Tensor,
        img_features: torch.Tensor,
        sampled_rgb: torch.Tensor,
        obs_visibility_mask: torch.Tensor,
        prior_confidence_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Chunked forward that returns RGB logits before sigmoid."""
        N = voxel_features.shape[0]
        if N <= self.chunk_n:
            return self._forward_chunk(
                voxel_features,
                img_features,
                sampled_rgb,
                obs_visibility_mask,
                prior_confidence_mask,
            )

        out_chunks = []
        for start in range(0, N, self.chunk_n):
            end = min(start + self.chunk_n, N)
            out_chunks.append(
                self._forward_chunk(
                    voxel_features[start:end],
                    img_features[start:end],
                    sampled_rgb[start:end],
                    obs_visibility_mask[start:end],
                    prior_confidence_mask[start:end],
                ),
            )
        return torch.cat(out_chunks, dim=0)
