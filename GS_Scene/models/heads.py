"""Prediction heads for Gaussian attributes."""

from typing import Dict, Optional

import torch
import torch.nn as nn
from einops import rearrange


def sh_num_coeffs(sh_degree: int) -> int:
    """`(D+1)^2` for a given SH degree D."""
    return (int(sh_degree) + 1) ** 2


class PredictionHeads(nn.Module):
    """Decode transformer features into Gaussian attributes."""

    def __init__(
        self,
        dim: int = 128,
        semantic_dim: int = 20,
        opacity_init_bias: float = -0.1,
        dyn_head_hidden: int = 64,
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

        # DGGT-style dynamic confidence head:
        # 输入与 sem/conf 共享同一套 query_feats，独立分支
        self.head_dyn = nn.Sequential(
            nn.Linear(dim, dyn_head_hidden),
            nn.LayerNorm(dyn_head_hidden),
            nn.GELU(),
            nn.Linear(dyn_head_hidden, 1),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.constant_(self.head_opacity[-1].bias, self.opacity_init_bias)
        nn.init.constant_(self.head_scale[-1].bias, 1.5)
        nn.init.normal_(self.head_rot.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.head_rot.bias)
        # 静态先验偏置：模型初始倾向于预测"静态"
        nn.init.constant_(self.head_dyn[-1].bias, -1.0)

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
        dyn_logits = self.head_dyn(features)  # [N, K, 1]

        return {
            "xyz": xyz,
            "rot": rot,
            "scale": scale,
            "opacity": opacity,
            "sem": sem,
            "conf": conf,
            "dyn_logits": dyn_logits,
        }


class SHColorHead(nn.Module):
    """从体素-场景融合特征预测 3DGS 球谐颜色系数。

    设计要点（对齐经典 3DGS 与 GaussianFormer / PAGS）：
    - `sh_dc: (N, K, 3)` 代表 l=0 分量（`f_dc`），初始化靠 DINOv2 特征驱动。
    - `sh_rest: (N, K, M_rest, 3)` 代表 l>=1 分量（`f_rest`），最后一层
      零初始化，防止冷启动阶段污染 DC。
    - 通过 `sh_degree` 控制阶数 D（默认 3 → 共 16 个系数）。

    输入:
        fused_feats: `(N, K, dim)` Gaussian query 的融合特征（可直接来自
            decoder 输出，也可在外部与 scene_token latent 做 cross-attn）。

    输出:
        dict with:
          - "sh_dc":   `(N, K, 3)`
          - "sh_rest": `(N, K, (D+1)^2 - 1, 3)`
    """

    def __init__(
        self,
        dim: int = 128,
        sh_degree: int = 3,
        hidden_dim: int = 192,
    ) -> None:
        super().__init__()
        if sh_degree < 0:
            raise ValueError(f"sh_degree must be >=0, got {sh_degree}")
        self.sh_degree = int(sh_degree)
        self.num_rest = sh_num_coeffs(self.sh_degree) - 1
        self._dc_scale = 0.28209479177387814  # 1 / (2 * sqrt(pi)) — 3DGS 约定

        self.dc_head = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 3),
        )
        if self.num_rest > 0:
            self.rest_head = nn.Sequential(
                nn.Linear(dim, hidden_dim),
                nn.GELU(),
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, self.num_rest * 3),
            )
            nn.init.zeros_(self.rest_head[-1].weight)
            nn.init.zeros_(self.rest_head[-1].bias)
        else:
            self.rest_head = None

        nn.init.normal_(self.dc_head[-1].weight, std=0.01)
        nn.init.zeros_(self.dc_head[-1].bias)

    def forward(
        self,
        fused_feats: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Predict SH coefficients.

        Args:
            fused_feats: `(N, K, dim)` per-query fused feature.

        Returns:
            {"sh_dc": (N, K, 3), "sh_rest": (N, K, M_rest, 3)}
        """
        if fused_feats.ndim != 3:
            raise ValueError(
                f"SHColorHead expects (N, K, dim), got {tuple(fused_feats.shape)}"
            )
        N, K, _ = fused_feats.shape

        sh_dc = self.dc_head(fused_feats)
        out: Dict[str, torch.Tensor] = {"sh_dc": sh_dc}
        if self.rest_head is not None:
            rest_flat = self.rest_head(fused_feats)
            sh_rest = rearrange(
                rest_flat,
                "n k (m c) -> n k m c",
                m=self.num_rest,
                c=3,
            )
        else:
            sh_rest = fused_feats.new_zeros(N, K, 0, 3)
        out["sh_rest"] = sh_rest
        return out

    @staticmethod
    def assemble_shs(
        sh_dc: torch.Tensor,
        sh_rest: torch.Tensor,
    ) -> torch.Tensor:
        """组装 `shs (N, (D+1)^2, 3)` 用于 gsplat 渲染。

        Args:
            sh_dc:   `(N, 3)`（已 flatten 过 K 维）。
            sh_rest: `(N, M_rest, 3)`。
        """
        if sh_dc.ndim != 2 or sh_dc.shape[-1] != 3:
            raise ValueError(f"sh_dc expected (N,3), got {tuple(sh_dc.shape)}")
        dc = sh_dc.unsqueeze(1)  # (N, 1, 3)
        if sh_rest.numel() == 0:
            return dc
        if sh_rest.ndim != 3 or sh_rest.shape[-1] != 3 or sh_rest.shape[0] != sh_dc.shape[0]:
            raise ValueError(
                f"sh_rest expected (N, M, 3) with same N as sh_dc, got {tuple(sh_rest.shape)}"
            )
        return torch.cat([dc, sh_rest], dim=1)
