"""DGGT 风格的 image-aligned dense RGB 解码器。

该模块不直接替换 per-Gaussian RGB，而是在目标视角 2D 平面上融合：
1. 首帧同相机视角的图像 token 特征（单层或 DPT 多层融合）
2. 当前渲染得到的 coarse RGB / depth / alpha / semantic / normal buffer

支持两种 token 融合模式:
- **单层模式** (use_dpt_fusion=False): 仅使用最终层 patch token，简单 conv 投影。
- **DPT 多层融合** (use_dpt_fusion=True): 使用来自 ViT 中间 4 层 token 的 DPT
  层级融合（从 DGGT DPTHead 移植），提供多尺度语义信息。

参考:
- DGGT DPTHead: project → resize → scratch → RefineNet
- Depth-Anything-V2 DPT architecture
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .dpt_fusion import DPTTokenFusion


def _make_group_norm(num_channels: int) -> nn.GroupNorm:
    groups = min(8, num_channels)
    while groups > 1 and num_channels % groups != 0:
        groups -= 1
    return nn.GroupNorm(groups, num_channels)


class _ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            _make_group_norm(out_channels),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DenseColorDecoder(nn.Module):
    """目标视角 image-aligned dense RGB 解码器。

    Args:
        image_feat_dim: 图像 token 通道数（ViT embed_dim, 默认 1024）。
        semantic_dim: 语义类别数。
        hidden_dim: 融合隐藏通道数。
        use_dpt_fusion: 启用 DPT 多层 token 融合（需提供中间层特征）。
        dpt_out_channels: DPT 各层投影通道数，len=4。
        patch_size: ViT patch 大小（用于 DPT 位置编码）。
    """

    def __init__(
        self,
        image_feat_dim: int = 1024,
        semantic_dim: int = 20,
        hidden_dim: int = 256,
        use_dpt_fusion: bool = False,
        dpt_out_channels: Optional[list[int]] = None,
        patch_size: int = 14,
    ) -> None:
        super().__init__()
        self.semantic_dim = semantic_dim
        self.use_dpt_fusion = use_dpt_fusion

        if use_dpt_fusion:
            self.dpt_fusion = DPTTokenFusion(
                dim_in=image_feat_dim,
                features=hidden_dim,
                out_channels=dpt_out_channels,
                patch_size=patch_size,
                pos_embed=True,
            )
            self.token_proj = None
        else:
            self.dpt_fusion = None
            self.token_proj = nn.Sequential(
                nn.Conv2d(image_feat_dim, hidden_dim, 1, bias=False),
                _make_group_norm(hidden_dim),
                nn.GELU(),
                _ConvBlock(hidden_dim, hidden_dim),
            )

        render_in_channels = 3 + 1 + 1 + semantic_dim + 3
        self.render_proj = nn.Sequential(
            _ConvBlock(render_in_channels, hidden_dim // 2),
            _ConvBlock(hidden_dim // 2, hidden_dim),
        )

        self.fusion = nn.Sequential(
            _ConvBlock(hidden_dim * 2, hidden_dim),
            _ConvBlock(hidden_dim, hidden_dim // 2),
            nn.Conv2d(hidden_dim // 2, 3, 1, bias=True),
        )

        self.residual_gate = nn.Parameter(torch.tensor(0.0))

    @staticmethod
    def _safe_logit(x: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
        x = x.clamp(eps, 1.0 - eps)
        return torch.log(x / (1.0 - x))

    def forward(
        self,
        coarse_rgb: torch.Tensor,
        depth: torch.Tensor,
        alpha: torch.Tensor,
        semantic_logits: torch.Tensor,
        render_normal: torch.Tensor,
        image_feat: Optional[torch.Tensor] = None,
        multi_layer_feats: Optional[list[torch.Tensor]] = None,
    ) -> torch.Tensor:
        """输出目标视角 RGB 预测。

        Args:
            coarse_rgb: [B, 3, H, W] 当前高斯渲染的 coarse RGB。
            depth: [B, 1, H, W] 渲染深度。
            alpha: [B, 1, H, W] 渲染 alpha。
            semantic_logits: [B, S, H, W] 渲染语义 logits。
            render_normal: [B, 3, H, W] 渲染法线。
            image_feat: [B, C, H_p, W_p] 单层 token 特征（单层模式）。
            multi_layer_feats: list of [B, H_p, W_p, C] 多层 token 特征（DPT 模式）。
        """
        target_hw = coarse_rgb.shape[-2:]
        aspect_ratio = float(target_hw[1]) / float(target_hw[0])

        if self.dpt_fusion is not None and multi_layer_feats is not None:
            token_feat = self.dpt_fusion(
                multi_layer_feats, aspect_ratio=aspect_ratio,
            )
        elif self.token_proj is not None and image_feat is not None:
            token_feat = self.token_proj(image_feat)
        else:
            raise ValueError(
                "DenseColorDecoder requires either multi_layer_feats "
                "(DPT mode) or image_feat (single-layer mode)."
            )

        token_feat = F.interpolate(
            token_feat, size=target_hw, mode="bilinear", align_corners=False,
        )

        semantic_prob = torch.softmax(
            semantic_logits.float(), dim=1,
        ).to(coarse_rgb.dtype)
        depth_feat = torch.log1p(depth.clamp_min(0.0))
        render_input = torch.cat(
            [coarse_rgb, depth_feat, alpha, semantic_prob, render_normal],
            dim=1,
        )
        render_feat = self.render_proj(render_input)

        residual_logits = self.fusion(
            torch.cat([token_feat, render_feat], dim=1),
        )
        gate = torch.sigmoid(self.residual_gate)
        coarse_logits = self._safe_logit(coarse_rgb)
        pred_logits = coarse_logits + gate * residual_logits
        return torch.sigmoid(pred_logits)
