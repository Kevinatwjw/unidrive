"""DGGT DPT 风格多层 token 融合模块。

从 DGGT (dpt_head.py) 直接移植核心 DPT 组件：
- ResidualConvUnit / FeatureFusionBlock: 层级特征融合
- DPTTokenFusion: 多层 ViT token → 统一 dense feature map

参考:
- DPT (https://arxiv.org/abs/2103.13413)
- DGGT (https://github.com/facebookresearch/dggt)
- Depth-Anything-V2 (https://github.com/DepthAnything/Depth-Anything-V2)
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Positional embedding utils (from DGGT heads/utils.py) ──────────────


def _make_sincos_pos_embed(
    embed_dim: int, pos: torch.Tensor, omega_0: float = 100.0,
) -> torch.Tensor:
    """1-D sinusoidal positional embedding."""
    assert embed_dim % 2 == 0
    omega = torch.arange(embed_dim // 2, dtype=torch.double, device=pos.device)
    omega = 1.0 / omega_0 ** (omega / (embed_dim / 2.0))
    pos = pos.reshape(-1)
    out = torch.einsum("m,d->md", pos.double(), omega)
    return torch.cat([torch.sin(out), torch.cos(out)], dim=1).float()


def _create_uv_grid(
    width: int,
    height: int,
    aspect_ratio: Optional[float] = None,
    dtype: Optional[torch.dtype] = None,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Normalised 2-D UV grid."""
    if aspect_ratio is None:
        aspect_ratio = float(width) / float(height)
    diag = (aspect_ratio ** 2 + 1.0) ** 0.5
    sx, sy = aspect_ratio / diag, 1.0 / diag
    lx = -sx * (width - 1) / width
    rx = sx * (width - 1) / width
    ty = -sy * (height - 1) / height
    by = sy * (height - 1) / height
    xs = torch.linspace(lx, rx, steps=width, dtype=dtype, device=device)
    ys = torch.linspace(ty, by, steps=height, dtype=dtype, device=device)
    uu, vv = torch.meshgrid(xs, ys, indexing="xy")
    return torch.stack((uu, vv), dim=-1)


def _pos_grid_to_embed(
    pos_grid: torch.Tensor, embed_dim: int, omega_0: float = 100.0,
) -> torch.Tensor:
    """(H, W, 2) → (H, W, embed_dim) sinusoidal embedding."""
    H, W, _ = pos_grid.shape
    flat = pos_grid.reshape(-1, 2)
    ex = _make_sincos_pos_embed(embed_dim // 2, flat[:, 0], omega_0)
    ey = _make_sincos_pos_embed(embed_dim // 2, flat[:, 1], omega_0)
    return torch.cat([ex, ey], dim=-1).view(H, W, embed_dim)


# ── Memory-safe interpolation (from DGGT dpt_head.py) ──────────────────


def _custom_interpolate(
    x: torch.Tensor,
    size: Optional[Tuple[int, int]] = None,
    scale_factor: Optional[float] = None,
    mode: str = "bilinear",
    align_corners: bool = True,
) -> torch.Tensor:
    if size is None:
        assert scale_factor is not None
        size = (int(x.shape[-2] * scale_factor), int(x.shape[-1] * scale_factor))
    INT_MAX = 1_610_612_736
    n_elem = size[0] * size[1] * x.shape[0] * x.shape[1]
    if n_elem > INT_MAX:
        n_chunks = (n_elem // INT_MAX) + 1
        chunks = torch.chunk(x, n_chunks, dim=0)
        parts = [
            F.interpolate(c, size=size, mode=mode, align_corners=align_corners)
            for c in chunks
        ]
        return torch.cat(parts, dim=0).contiguous()
    return F.interpolate(x, size=size, mode=mode, align_corners=align_corners)


# ── Core DPT components (from DGGT dpt_head.py) ────────────────────────


class _ResidualConvUnit(nn.Module):
    """残差卷积单元（DGGT 原版）。"""

    def __init__(self, features: int, groups: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            features, features, 3, 1, 1, bias=True, groups=groups,
        )
        self.conv2 = nn.Conv2d(
            features, features, 3, 1, 1, bias=True, groups=groups,
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(x)
        out = self.conv1(out)
        out = self.act(out)
        out = self.conv2(out)
        return out + x


class _FeatureFusionBlock(nn.Module):
    """层级特征融合块（DGGT 原版，去除 quantization helper）。"""

    def __init__(
        self,
        features: int,
        *,
        has_residual: bool = True,
        groups: int = 1,
    ) -> None:
        super().__init__()
        self.has_residual = has_residual
        if has_residual:
            self.resConfUnit1 = _ResidualConvUnit(features, groups)
        self.resConfUnit2 = _ResidualConvUnit(features, groups)
        self.out_conv = nn.Conv2d(
            features, features, 1, 1, 0, bias=True, groups=groups,
        )

    def forward(
        self, *xs: torch.Tensor, size: Optional[Tuple[int, int]] = None,
    ) -> torch.Tensor:
        out = xs[0]
        if self.has_residual:
            out = out + self.resConfUnit1(xs[1])
        out = self.resConfUnit2(out)
        if size is not None:
            out = _custom_interpolate(out, size=size)
        else:
            out = _custom_interpolate(out, scale_factor=2)
        return self.out_conv(out)


# ── DPT Token Fusion ───────────────────────────────────────────────────


class DPTTokenFusion(nn.Module):
    """多层 ViT token DPT 融合：4 个中间层 → 统一 dense feature map。

    直接从 DGGT DPTHead 移植的核心融合管线（feature_only 模式），
    保留 project → resize → scratch → RefineNet 层级融合架构。

    输入: 4 个 [BS, H_p, W_p, C] 的 patch token feature map
    输出: [BS, features, H_fused, W_fused] 融合 feature
          其中 H_fused ≈ 4*H_p, W_fused ≈ 4*W_p
    """

    def __init__(
        self,
        dim_in: int = 1024,
        features: int = 256,
        out_channels: Optional[list[int]] = None,
        patch_size: int = 14,
        pos_embed: bool = True,
    ) -> None:
        super().__init__()
        if out_channels is None:
            out_channels = [256, 512, 1024, 1024]
        assert len(out_channels) == 4

        self.patch_size = patch_size
        self.pos_embed = pos_embed
        self.features = features

        self.norm = nn.LayerNorm(dim_in)

        self.projects = nn.ModuleList([
            nn.Conv2d(dim_in, oc, 1, 1, 0) for oc in out_channels
        ])

        self.resize_layers = nn.ModuleList([
            nn.ConvTranspose2d(out_channels[0], out_channels[0], 4, 4, 0),
            nn.ConvTranspose2d(out_channels[1], out_channels[1], 2, 2, 0),
            nn.Identity(),
            nn.Conv2d(out_channels[3], out_channels[3], 3, 2, 1),
        ])

        self.layer1_rn = nn.Conv2d(out_channels[0], features, 3, 1, 1, bias=False)
        self.layer2_rn = nn.Conv2d(out_channels[1], features, 3, 1, 1, bias=False)
        self.layer3_rn = nn.Conv2d(out_channels[2], features, 3, 1, 1, bias=False)
        self.layer4_rn = nn.Conv2d(out_channels[3], features, 3, 1, 1, bias=False)

        self.refinenet4 = _FeatureFusionBlock(features, has_residual=False)
        self.refinenet3 = _FeatureFusionBlock(features)
        self.refinenet2 = _FeatureFusionBlock(features)
        self.refinenet1 = _FeatureFusionBlock(features)

        self.output_conv = nn.Conv2d(features, features, 3, 1, 1)

    def _apply_pos_embed(
        self, x: torch.Tensor, aspect_ratio: float, ratio: float = 0.1,
    ) -> torch.Tensor:
        H, W = x.shape[-2], x.shape[-1]
        grid = _create_uv_grid(
            W, H, aspect_ratio=aspect_ratio, dtype=x.dtype, device=x.device,
        )
        emb = _pos_grid_to_embed(grid, x.shape[1])
        emb = (emb * ratio).permute(2, 0, 1).unsqueeze(0)
        return x + emb.expand_as(x)

    def forward(
        self,
        multi_layer_feats: list[torch.Tensor],
        aspect_ratio: float = 1.75,
    ) -> torch.Tensor:
        """融合 4 个中间层 patch-token feature map。

        Args:
            multi_layer_feats: 4 个 [BS, H_p, W_p, C] tensor（按层序排列）。
            aspect_ratio: 原始图像 W/H，用于 sinusoidal 位置编码。

        Returns:
            [BS, features, H_fused, W_fused] 融合后的 dense feature。
        """
        assert len(multi_layer_feats) == 4

        out: list[torch.Tensor] = []
        for i, feat in enumerate(multi_layer_feats):
            BS, Hp, Wp, C = feat.shape
            x = feat.reshape(BS, Hp * Wp, C)
            x = self.norm(x)
            x = x.permute(0, 2, 1).reshape(BS, C, Hp, Wp)
            x = self.projects[i](x)
            if self.pos_embed:
                x = self._apply_pos_embed(x, aspect_ratio)
            x = self.resize_layers[i](x)
            out.append(x)

        l1_rn = self.layer1_rn(out[0])
        l2_rn = self.layer2_rn(out[1])
        l3_rn = self.layer3_rn(out[2])
        l4_rn = self.layer4_rn(out[3])

        fused = self.refinenet4(l4_rn, size=l3_rn.shape[2:])
        fused = self.refinenet3(fused, l3_rn, size=l2_rn.shape[2:])
        fused = self.refinenet2(fused, l2_rn, size=l1_rn.shape[2:])
        fused = self.refinenet1(fused, l1_rn)

        return self.output_conv(fused)
