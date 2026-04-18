"""Budget delta refiner for per-voxel Gaussian pruning.

本模块被挂载为 ``count_predictor``（历史命名），但语义已升级为
**budget delta refiner**：预测对 decoder 产生的 ``base_keep_ratio`` 的残差修正。

设计目标：
- 只输出 **一条** 残差信号 ``budget_delta_keep_ratio``，避免与最终预算字段
  ``keep_ratio`` / ``keep_count_v`` 语义重叠。
- 末层零初始化，保证初始 ``delta == 0``，即最终预算等价于 base budget，
  便于 warm-start 和稳定训练。
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class GaussianCountPredictor(nn.Module):
    """Predict residual correction to ``base_keep_ratio``.

    Notes
    -----
    - 该类名为历史兼容保留；实际语义为 BudgetDeltaRefiner。
    - 输出范围为 ``(-delta_max, +delta_max)``，通过 ``tanh`` 有界。
    """

    def __init__(
        self,
        voxel_feat_dim: int = 128,
        max_queries: int = 24,  # noqa: ARG002 (kept for checkpoint/config compatibility)
        hidden: int = 64,
        delta_max: float = 0.15,
        n_priors: int = 6,
    ) -> None:
        super().__init__()
        self.delta_max = float(delta_max)
        self.n_priors = int(n_priors)
        self.mlp = nn.Sequential(
            nn.Linear(voxel_feat_dim + self.n_priors, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(
        self,
        pooled_feat: torch.Tensor,
        scalar_priors: torch.Tensor,
        *,
        delta_max: Optional[float] = None,
    ) -> torch.Tensor:
        """Predict ``budget_delta_keep_ratio``.

        Args:
            pooled_feat: ``[N, D]`` pooled decoder features (e.g. out_feats.mean(dim=1)).
            scalar_priors: ``[N, P]`` scalar priors. ``P`` must equal ``n_priors``.
            delta_max: Optional override for output clamp range.

        Returns:
            ``budget_delta_keep_ratio`` with shape ``[N, 1]``.
        """
        if pooled_feat.dim() != 2:
            raise ValueError(f"pooled_feat must be [N,D], got {tuple(pooled_feat.shape)}")
        if scalar_priors.dim() != 2:
            raise ValueError(
                f"scalar_priors must be [N,P], got {tuple(scalar_priors.shape)}"
            )
        if scalar_priors.shape[0] != pooled_feat.shape[0]:
            raise ValueError(
                "pooled_feat/scalar_priors batch mismatch: "
                f"{pooled_feat.shape[0]} vs {scalar_priors.shape[0]}"
            )
        if scalar_priors.shape[1] != self.n_priors:
            raise ValueError(
                f"Expected scalar_priors last dim {self.n_priors}, got {scalar_priors.shape[1]}"
            )

        cap = float(self.delta_max if delta_max is None else delta_max)
        x = torch.cat([pooled_feat, scalar_priors], dim=-1)
        return torch.tanh(self.mlp(x)) * cap
