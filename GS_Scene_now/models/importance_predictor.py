"""连续 Importance 预测器。

替代硬编码的 query_mask（近密远疏），通过 MLP 预测每个高斯的连续重要性分数。
重要性分数直接调制 opacity，使密度分布可学习、可微分。

参考:
- PixelGaussian: 动态高斯数量预测
- GaussianFormer v2: 自适应密度控制
- LightGaussian: importance score pruning

工作方式:
    importance ∈ [0, 1] 通过 sigmoid 激活
    在 GaussianAdapter 中: opacity = raw_opacity * importance
    这样低重要性的高斯自然变透明，等效于动态数量控制
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ImportancePredictor(nn.Module):
    """连续 Importance 预测器。

    输入:
        features:    [N, K, dim]      Transformer decoder 输出
        sem_onehot:  [N, num_classes] 语义 one-hot（体素级）
        radius:      [N]             到原点的 XY 距离（米）

    输出:
        importance:  [N, K, 1]       连续重要性分数 ∈ [0, 1]
    """

    def __init__(
        self,
        dim: int = 128,
        num_classes: int = 20,
        hidden_dim: int = 64,
    ):
        super().__init__()

        self.dist_enc = nn.Sequential(
            nn.Linear(1, 32),
            nn.GELU(),
        )

        self.sem_enc = nn.Sequential(
            nn.Linear(num_classes, 32),
            nn.GELU(),
        )

        self.mlp = nn.Sequential(
            nn.Linear(dim + 32 + 32, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

        nn.init.constant_(self.mlp[-1].bias, 2.0)

    def forward(
        self,
        features: torch.Tensor,
        sem_onehot: torch.Tensor,
        radius: torch.Tensor,
    ) -> torch.Tensor:
        """
        Returns:
            importance: [N, K, 1]  sigmoid-activated importance score
        """
        N, K, dim = features.shape

        dist_feat = self.dist_enc(radius.unsqueeze(-1))  # [N, 32]
        sem_feat = self.sem_enc(sem_onehot)               # [N, 32]

        cond = torch.cat([dist_feat, sem_feat], dim=-1)   # [N, 64]
        cond = cond.unsqueeze(1).expand(-1, K, -1)        # [N, K, 64]

        x = torch.cat([features, cond], dim=-1)           # [N, K, dim+64]
        logits = self.mlp(x)                              # [N, K, 1]
        importance = torch.sigmoid(logits)

        return importance
