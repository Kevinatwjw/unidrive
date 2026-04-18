"""Angular + L1 法线损失。

替代简单的 cosine similarity loss，提供更好的梯度行为。

参考:
- DN-Splatter (WACV 2025): angular loss 在大偏差处有更强梯度
- Normal-GS (NeurIPS 2024): combined angular + L1
- GeoWizard: multi-scale normal supervision
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Optional


class AngularL1NormalLoss(nn.Module):
    """Angular + L1 法线损失。

    L = w_angular * L_angular + w_l1 * L_l1

    L_angular = mean(arccos(clamp(dot(pred, gt), -1, 1)))
    L_l1      = mean(|pred - gt|)

    相比单纯的 cosine_similarity_loss (= 1 - cos):
    - angular loss 在接近正交 (90°) 时梯度恒定不衰减
    - L1 提供几何空间的直接约束
    """

    def __init__(
        self,
        w_angular: float = 1.0,
        w_l1: float = 0.5,
        min_depth: float = 0.1,
        max_depth: float = 80.0,
    ):
        super().__init__()
        self.w_angular = w_angular
        self.w_l1 = w_l1
        self.min_depth = min_depth
        self.max_depth = max_depth

    def forward(
        self,
        pred_normal: Tensor,
        gt_normal: Tensor,
        render_depth: Tensor,
        valid_mask: Optional[Tensor] = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """
        Args:
            pred_normal: [B, 3, H, W] 预测法线
            gt_normal: [B, 3, H, W] GT 法线
            render_depth: [B, 1, H, W] 渲染深度（用于构建有效区域掩码）
            valid_mask: [B, 1, H, W] 额外有效掩码（可选）

        Returns:
            loss: 标量
            log_dict: 包含子项的字典
        """
        if render_depth.dim() == 3:
            render_depth = render_depth.unsqueeze(1)

        mask = (render_depth > self.min_depth) & (render_depth < self.max_depth)

        gt_norm_len = gt_normal.norm(dim=1, keepdim=True)
        mask = mask & (gt_norm_len > 0.1)

        if valid_mask is not None:
            if valid_mask.dim() == 3:
                valid_mask = valid_mask.unsqueeze(1)
            mask = mask & valid_mask.bool()

        n_valid = mask.sum().item()
        if n_valid == 0:
            zero = pred_normal.new_tensor(0.0)
            return zero, {"angular": zero, "l1": zero, "n_valid": zero}

        mask_3 = mask.expand_as(pred_normal)

        pred_n = F.normalize(pred_normal, p=2, dim=1)
        gt_n = F.normalize(gt_normal, p=2, dim=1)

        cos_sim = (pred_n * gt_n).sum(dim=1, keepdim=True)
        cos_sim = cos_sim.clamp(-1.0 + 1e-6, 1.0 - 1e-6)

        angular = torch.acos(cos_sim)  # [B, 1, H, W] radians
        loss_angular = angular[mask].mean()

        diff = torch.abs(pred_n - gt_n)
        loss_l1 = diff[mask_3].mean()

        loss = self.w_angular * loss_angular + self.w_l1 * loss_l1

        log_dict = {
            "angular": loss_angular,
            "l1": loss_l1,
            "n_valid": pred_normal.new_tensor(float(n_valid)),
            "mean_angle_deg": loss_angular.detach() * (180.0 / 3.14159),
        }
        return loss, log_dict
