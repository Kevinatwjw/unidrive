"""Compress multi-view image tokens into a small scene-token memory bank.

This module is a minimal in-repo adaptation of the Perceiver-style resampler
used in MuDG. It keeps the main ideas that matter for this project:
- project high-dimensional image tokens down to the decoder dim first;
- use learnable latent queries as explicit scene memory tokens;
- let keys / values see both image tokens and current latents for stability;
- finish with output projection + LayerNorm so the token distribution matches
  the downstream Gaussian decoder more naturally.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


def _reshape_heads(x: torch.Tensor, heads: int) -> torch.Tensor:
    batch, length, width = x.shape
    x = x.view(batch, length, heads, -1)
    return x.transpose(1, 2)


class _PerceiverAttention(nn.Module):
    """MuDG-style Perceiver attention with latent self-stabilization."""

    def __init__(self, dim: int, dim_head: int = 64, heads: int = 8) -> None:
        super().__init__()
        self.dim_head = dim_head
        self.heads = heads
        inner_dim = dim_head * heads

        self.norm_x = nn.LayerNorm(dim)
        self.norm_latent = nn.LayerNorm(dim)
        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_kv = nn.Linear(dim, inner_dim * 2, bias=False)
        self.to_out = nn.Linear(inner_dim, dim, bias=False)

    def forward(self, x: torch.Tensor, latents: torch.Tensor) -> torch.Tensor:
        x = self.norm_x(x)
        latents = self.norm_latent(latents)

        q = _reshape_heads(self.to_q(latents), self.heads)
        kv_input = torch.cat([x, latents], dim=-2)
        k, v = self.to_kv(kv_input).chunk(2, dim=-1)
        k = _reshape_heads(k, self.heads)
        v = _reshape_heads(v, self.heads)

        scale = 1.0 / math.sqrt(math.sqrt(self.dim_head))
        attn = (q * scale) @ (k * scale).transpose(-2, -1)
        attn = torch.softmax(attn.float(), dim=-1).to(dtype=q.dtype)
        out = attn @ v
        out = out.transpose(1, 2).reshape(latents.shape[0], latents.shape[1], -1)
        return self.to_out(out)


def _feed_forward(dim: int, mult: int = 4) -> nn.Sequential:
    inner_dim = int(dim * mult)
    return nn.Sequential(
        nn.LayerNorm(dim),
        nn.Linear(dim, inner_dim, bias=False),
        nn.GELU(),
        nn.Linear(inner_dim, dim, bias=False),
    )


class SceneTokenCompressor(nn.Module):
    """Compress `[B, S, H, W, C_img]` tokens into `[B, M, dim]` scene memory."""

    def __init__(
        self,
        img_dim: int = 1024,
        dim_out: int = 128,
        num_tokens: int = 16,
        num_heads: int = 8,
        num_layers: int = 2,
        num_views: int = 6,
        dim_head: int | None = None,
        ff_mult: int = 4,
    ) -> None:
        super().__init__()
        if dim_head is None:
            dim_head = max(16, dim_out // max(num_heads, 1))

        self.num_tokens = int(num_tokens)
        self.view_embed = nn.Embedding(num_views, img_dim)
        self.proj_in = nn.Linear(img_dim, dim_out, bias=False)
        self.latents = nn.Parameter(torch.randn(1, num_tokens, dim_out) / math.sqrt(dim_out))
        self.layers = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        _PerceiverAttention(dim=dim_out, dim_head=dim_head, heads=num_heads),
                        _feed_forward(dim_out, mult=ff_mult),
                    ]
                )
                for _ in range(num_layers)
            ]
        )
        self.proj_out = nn.Linear(dim_out, dim_out, bias=False)
        self.norm_out = nn.LayerNorm(dim_out)

        nn.init.normal_(self.view_embed.weight, std=0.02)
        nn.init.xavier_uniform_(self.proj_in.weight)
        nn.init.xavier_uniform_(self.proj_out.weight)

    def forward(self, img_feat_2d: torch.Tensor) -> torch.Tensor:
        batch, num_views, h_p, w_p, img_dim = img_feat_2d.shape
        if num_views > self.view_embed.num_embeddings:
            raise ValueError(
                f"SceneTokenCompressor only has {self.view_embed.num_embeddings} view embeddings, "
                f"but received {num_views} views."
            )

        view_bias = self.view_embed.weight[:num_views].view(1, num_views, 1, 1, img_dim)
        x = img_feat_2d + view_bias
        x = x.reshape(batch, num_views * h_p * w_p, img_dim)
        x = self.proj_in(x)

        latents = self.latents.expand(batch, -1, -1)
        for attn, ff in self.layers:
            latents = latents + attn(x, latents)
            latents = latents + ff(latents)

        return self.norm_out(self.proj_out(latents))
