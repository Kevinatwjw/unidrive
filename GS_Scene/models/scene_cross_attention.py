"""Lightweight query-to-scene-token cross-attention for appearance decoding.

The key/value side is already compressed to a short scene-token bank `[B, M, C]`,
so this module intentionally stays as standard token-level MHA instead of using
deformable image-feature aggregation. It keeps the branch cheap and aligned with
the actual tensor semantics in this project.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class QuerySceneCrossAttention(nn.Module):
    """Read compressed scene tokens from per-voxel Gaussian queries."""

    def __init__(
        self,
        dim: int = 128,
        num_heads: int = 8,
        dropout: float = 0.0,
        num_layers: int = 1,
    ) -> None:
        super().__init__()

        self.layers = nn.ModuleList([
            nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
            for _ in range(num_layers)
        ])
        self.norms_q = nn.ModuleList([nn.LayerNorm(dim) for _ in range(num_layers)])
        self.norms_kv = nn.ModuleList([nn.LayerNorm(dim) for _ in range(num_layers)])
        self.norms_ffn = nn.ModuleList([nn.LayerNorm(dim) for _ in range(num_layers)])
        self.ffns = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(dim, dim * 4),
                    nn.GELU(),
                    nn.Linear(dim * 4, dim),
                )
                for _ in range(num_layers)
            ]
        )

        self.attn_gate = nn.Parameter(torch.full((1,), -4.0))
        self.ffn_gate = nn.Parameter(torch.full((1,), -4.0))

        self._init_weights()

    def _init_weights(self) -> None:
        for attn in self.layers:
            nn.init.zeros_(attn.out_proj.weight)
            nn.init.zeros_(attn.out_proj.bias)
        for ffn in self.ffns:
            nn.init.zeros_(ffn[-1].weight)
            nn.init.zeros_(ffn[-1].bias)

    def forward(
        self,
        q: torch.Tensor,
        scene_tokens: torch.Tensor,
        batch_idx: torch.Tensor,
    ) -> torch.Tensor:
        """Apply cross-attention from gaussian queries to scene tokens.

        Args:
            q:             [N, K, dim]  体素高斯 query（decoder 输出）。
            scene_tokens:  [B, M, dim]  场景记忆（SceneTokenCompressor 输出）。
            batch_idx:     [N]          每个体素对应的 batch 元素索引（0..B-1）。

        Returns:
            q_fused: [N, K, dim]  融合场景信息后的 query 特征。
        """
        scene_per_voxel = scene_tokens[batch_idx.long()]

        attn_g = torch.sigmoid(self.attn_gate)
        ffn_g = torch.sigmoid(self.ffn_gate)

        out = q
        for i, attn in enumerate(self.layers):
            q_in = self.norms_q[i](out)
            kv_in = self.norms_kv[i](scene_per_voxel)
            attn_out, _ = attn(q_in, kv_in, kv_in, need_weights=False)
            out = out + attn_g * attn_out
            ffn_out = self.ffns[i](self.norms_ffn[i](out))
            out = out + ffn_g * ffn_out

        return out
