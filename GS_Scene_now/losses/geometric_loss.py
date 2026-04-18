"""几何一致性损失模块。

[Geometric Loss] 混合深度损失 + 法向一致性损失。

参考实现：
- GaussianOcc/utils/loss_metric.py (silog_loss)
"""

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .functional import align_depth_least_square, cosine_similarity_loss, depth_to_normal


class GeometricConsistencyLoss(nn.Module):
    """几何一致性损失。

    结合稀疏 LiDAR 监督和稠密单目深度估计：
    1. 稀疏绝对深度损失：LiDAR 锚点
    2. 稠密相对深度损失：DAV3 仿射对齐
    3. 法向一致性损失：尺度无关的表面约束
    """

    def __init__(
        self,
        lambda_dense: float = 0.5,
        lambda_normal: float = 0.1,
        min_depth: float = 0.1,
        max_depth: float = 80.0,
    ) -> None:
        super().__init__()
        self.lambda_dense = lambda_dense
        self.lambda_normal = lambda_normal
        self.min_depth = min_depth
        self.max_depth = max_depth

    def _create_valid_mask(
        self,
        depth: Tensor,
        additional_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """创建有效深度掩码。"""
        if depth.dim() == 3:
            depth = depth.unsqueeze(1)

        valid = (
            (depth > self.min_depth)
            & (depth < self.max_depth)
            & torch.isfinite(depth)
        )

        if additional_mask is not None:
            if additional_mask.dim() == 3:
                additional_mask = additional_mask.unsqueeze(1)
            valid = valid & additional_mask.bool()

        return valid

    def forward(
        self,
        render_depth: Tensor,
        lidar_depth: Tensor,
        dav3_depth: Optional[Tensor] = None,
        intrinsics: Optional[Tensor] = None,
        mask: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        """计算几何一致性损失。

        支持仅稀疏 LiDAR 监督（dav3_depth=None）或混合监督。

        Args:
            render_depth: 渲染深度图 [B, 1, H, W]。
            lidar_depth: 稀疏 LiDAR 深度图 [B, 1, H, W]，有效像素 > 0。
            dav3_depth: DAV3 稠密深度图 [B, 1, H, W]，可选。
            intrinsics: 相机内参 [B, 3, 3]，法向损失需要，可选。
            mask: 可选的有效掩码。

        Returns:
            损失字典。
        """
        # 确保维度正确
        if render_depth.dim() == 3:
            render_depth = render_depth.unsqueeze(1)
        if lidar_depth.dim() == 3:
            lidar_depth = lidar_depth.unsqueeze(1)

        losses = {}

        # ========== 1. 稀疏深度损失（LiDAR 监督）==========
        lidar_valid = (lidar_depth > 0) & self._create_valid_mask(lidar_depth, mask)

        if lidar_valid.any():
            sparse_diff = torch.abs(render_depth - lidar_depth)
            sparse_diff = sparse_diff * lidar_valid.float()
            n_valid_sparse = lidar_valid.sum()
            loss_sparse = sparse_diff.sum() / n_valid_sparse
        else:
            loss_sparse = render_depth.new_tensor(0.0)

        losses["loss_sparse"] = loss_sparse
        loss_dense = render_depth.new_tensor(0.0)
        loss_normal = render_depth.new_tensor(0.0)

        # ========== 2. 稠密深度损失（需 dav3_depth）==========
        if dav3_depth is not None:
            if dav3_depth.dim() == 3:
                dav3_depth = dav3_depth.unsqueeze(1)
            dav3_valid = self._create_valid_mask(dav3_depth, mask)
            render_valid = self._create_valid_mask(render_depth, mask)
            dense_valid = dav3_valid & render_valid

            if dense_valid.any():
                render_depth_detached = render_depth.detach()
                aligned_dav3 = align_depth_least_square(
                    pred=dav3_depth,
                    target=render_depth_detached,
                    mask=dense_valid.squeeze(1),
                )
                dense_diff = torch.abs(render_depth - aligned_dav3)
                dense_diff = dense_diff * dense_valid.float()
                n_valid_dense = dense_valid.sum()
                loss_dense = dense_diff.sum() / n_valid_dense

        losses["loss_dense"] = loss_dense
        losses["loss_depth"] = loss_sparse + self.lambda_dense * loss_dense

        # ========== 3. 法向一致性损失（需 dav3_depth 和 intrinsics）==========
        if dav3_depth is not None and intrinsics is not None:
            normal_valid = self._create_valid_mask(render_depth, mask) & self._create_valid_mask(
                dav3_depth, mask
            )
            if normal_valid.any():
                pred_normal = depth_to_normal(render_depth, intrinsics)
                target_normal = depth_to_normal(dav3_depth, intrinsics)
                loss_normal = cosine_similarity_loss(
                    pred_normal, target_normal, mask=normal_valid, dim=1
                )

        losses["loss_normal"] = loss_normal

        # ========== 4. 总损失 ==========
        losses["loss_geometric"] = losses["loss_depth"] + self.lambda_normal * loss_normal

        return losses


class DepthSmoothLoss(nn.Module):
    """语义边缘感知深度平滑损失。

    参考 Monodepth2 / GaussianOcc get_smooth_loss:
      L = |∇D| * exp(-|∇I|)

    扩展: 当提供语义图时,在语义边界处禁止平滑（保护物体边缘锐利度）,
    内部区域强制平滑（消除体素网格伪影）。
    """

    def forward(
        self,
        depth: Tensor,
        image: Optional[Tensor] = None,
        semantic: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Args:
            depth: [B, 1, H, W]
            image: [B, 3, H, W] 用于 RGB 边缘感知 (可选)
            semantic: [B, H, W] long 或 [B, 1, H, W] 用于语义边缘感知 (可选)
        """
        grad_x = torch.abs(depth[:, :, :, :-1] - depth[:, :, :, 1:])
        grad_y = torch.abs(depth[:, :, :-1, :] - depth[:, :, 1:, :])

        # 默认权重 = 1（无感知时全局平滑）
        wx = grad_x.new_ones(grad_x.shape)
        wy = grad_y.new_ones(grad_y.shape)

        # 语义边缘: 跨边界不平滑
        if semantic is not None:
            sem = semantic.long()
            if sem.dim() == 4:
                sem = sem.squeeze(1)  # [B, H, W]
            edge_x = (sem[:, :, :-1] != sem[:, :, 1:]).unsqueeze(1).float()   # [B,1,H,W-1]
            edge_y = (sem[:, :-1, :] != sem[:, 1:, :]).unsqueeze(1).float()   # [B,1,H-1,W]
            wx = wx * (1.0 - edge_x)
            wy = wy * (1.0 - edge_y)

        # RGB 边缘: exp(-|∇I|)
        if image is not None:
            img_gx = torch.mean(torch.abs(image[:, :, :, :-1] - image[:, :, :, 1:]), 1, True)
            img_gy = torch.mean(torch.abs(image[:, :, :-1, :] - image[:, :, 1:, :]), 1, True)
            wx = wx * torch.exp(-img_gx)
            wy = wy * torch.exp(-img_gy)

        return (grad_x * wx).mean() + (grad_y * wy).mean()


class NormalDepthConsistencyLoss(nn.Module):
    """法线-深度一致性损失。

    渲染的解析法线（从高斯旋转提取）应与从渲染深度差分计算的法线一致。
    这为深度和法线提供了一个无需外部监督的互约束信号。

    参考: DN-Splatter (WACV 2025), VCR-GauS (ECCV 2024), 2DGS
    """

    def __init__(self, min_depth: float = 0.1, max_depth: float = 80.0) -> None:
        super().__init__()
        self.min_depth = min_depth
        self.max_depth = max_depth

    def forward(
        self,
        render_normal: Tensor,
        render_depth: Tensor,
        intrinsics: Tensor,
    ) -> Tensor:
        """
        Args:
            render_normal: [B, 3, H, W] 解析法线（从高斯旋转得到）
            render_depth:  [B, 1, H, W] 渲染深度
            intrinsics:    [B, 3, 3]
        """
        if render_depth.dim() == 3:
            render_depth = render_depth.unsqueeze(1)

        depth_normal = depth_to_normal(render_depth, intrinsics)  # [B, 3, H, W]

        valid = (
            (render_depth > self.min_depth)
            & (render_depth < self.max_depth)
        )
        # 边界 1px 处 depth_to_normal 为零，排除
        valid[:, :, :1, :] = False
        valid[:, :, -1:, :] = False
        valid[:, :, :, :1] = False
        valid[:, :, :, -1:] = False

        if not valid.any():
            return render_depth.new_tensor(0.0)

        return cosine_similarity_loss(render_normal, depth_normal, mask=valid, dim=1)


class SILogLoss(nn.Module):
    """Scale-Invariant Log Loss（参考 GaussianOcc）。"""

    def __init__(self, variance_focus: float = 0.85) -> None:
        super().__init__()
        self.variance_focus = variance_focus

    def forward(
        self,
        pred: Tensor,
        target: Tensor,
        mask: Tensor,
    ) -> Tensor:
        if not mask.any():
            return pred.new_tensor(0.0)

        d = torch.log(pred[mask]) - torch.log(target[mask])
        return torch.sqrt((d ** 2).mean() - self.variance_focus * (d.mean() ** 2)) * 10.0
