"""2D geometric supervision: depth, normal, and depth-warp photometric losses.

Consolidates all view-space geometric losses into one module:
- GeometricConsistencyLoss: sparse LiDAR depth supervision
- AngularL1NormalLoss: angular + L1 dense normal supervision
- DepthWarpPhotometricLoss: depth-warp cross-view photometric consistency

References:
- DN-Splatter (WACV 2025), Normal-GS (NeurIPS 2024): angular normal loss
- GaussianOcc / Monodepth2: SSIM + auto-masking warp
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .functional import align_depth_least_square, cosine_similarity_loss, depth_to_normal

_MIN_DEPTH: float = 0.1
_MAX_DEPTH: float = 80.0


# ---------------------------------------------------------------------------
# Sparse LiDAR depth
# ---------------------------------------------------------------------------

class GeometricConsistencyLoss(nn.Module):
    """Sparse LiDAR depth supervision with optional dense alignment."""

    def _valid_mask(
        self,
        depth: Tensor,
        extra: Optional[Tensor] = None,
    ) -> Tensor:
        if depth.dim() == 3:
            depth = depth.unsqueeze(1)
        valid = (depth > _MIN_DEPTH) & (depth < _MAX_DEPTH) & torch.isfinite(depth)
        if extra is not None:
            if extra.dim() == 3:
                extra = extra.unsqueeze(1)
            valid = valid & extra.bool()
        return valid

    def forward(
        self,
        render_depth: Tensor,
        lidar_depth: Tensor,
        dav3_depth: Optional[Tensor] = None,
        intrinsics: Optional[Tensor] = None,
        mask: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        if render_depth.dim() == 3:
            render_depth = render_depth.unsqueeze(1)
        if lidar_depth.dim() == 3:
            lidar_depth = lidar_depth.unsqueeze(1)

        lidar_valid = (lidar_depth > 0) & self._valid_mask(lidar_depth, mask)
        if lidar_valid.any():
            sparse_diff = torch.abs(render_depth - lidar_depth) * lidar_valid.float()
            loss_sparse = sparse_diff.sum() / lidar_valid.sum()
        else:
            loss_sparse = render_depth.new_tensor(0.0)

        losses: Dict[str, Tensor] = {"loss_sparse": loss_sparse}
        loss_dense = render_depth.new_tensor(0.0)
        loss_normal = render_depth.new_tensor(0.0)

        if dav3_depth is not None:
            if dav3_depth.dim() == 3:
                dav3_depth = dav3_depth.unsqueeze(1)
            dense_valid = self._valid_mask(dav3_depth, mask) & self._valid_mask(render_depth, mask)
            if dense_valid.any():
                aligned = align_depth_least_square(
                    pred=dav3_depth,
                    target=render_depth.detach(),
                    mask=dense_valid.squeeze(1),
                )
                loss_dense = (
                    torch.abs(render_depth - aligned) * dense_valid.float()
                ).sum() / dense_valid.sum()

        losses["loss_dense"] = loss_dense
        losses["loss_depth"] = loss_sparse

        if dav3_depth is not None and intrinsics is not None:
            nv = self._valid_mask(render_depth, mask) & self._valid_mask(dav3_depth, mask)
            if nv.any():
                loss_normal = cosine_similarity_loss(
                    depth_to_normal(render_depth, intrinsics),
                    depth_to_normal(dav3_depth, intrinsics),
                    mask=nv,
                    dim=1,
                )
        losses["loss_normal"] = loss_normal
        losses["loss_geometric"] = loss_sparse
        return losses


# ---------------------------------------------------------------------------
# Angular + L1 dense normal supervision
# ---------------------------------------------------------------------------

class AngularL1NormalLoss(nn.Module):
    """Angular + L1 normal loss.

    L = w_angular * arccos(dot(pred, gt)) + w_l1 * |pred - gt|

    Angular loss has constant gradient at near-orthogonal angles (unlike
    cosine similarity), while L1 provides direct geometric constraint.
    """

    _W_ANGULAR: float = 1.0
    _W_L1: float = 0.5

    def forward(
        self,
        pred_normal: Tensor,
        gt_normal: Tensor,
        render_depth: Tensor,
        valid_mask: Optional[Tensor] = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        if render_depth.dim() == 3:
            render_depth = render_depth.unsqueeze(1)

        mask = (render_depth > _MIN_DEPTH) & (render_depth < _MAX_DEPTH)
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

        cos_sim = (pred_n * gt_n).sum(dim=1, keepdim=True).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        angular = torch.acos(cos_sim)
        loss_angular = angular[mask].mean()
        loss_l1 = torch.abs(pred_n - gt_n)[mask_3].mean()

        loss = self._W_ANGULAR * loss_angular + self._W_L1 * loss_l1
        return loss, {
            "angular": loss_angular,
            "l1": loss_l1,
            "n_valid": pred_normal.new_tensor(float(n_valid)),
            "mean_angle_deg": loss_angular.detach() * (180.0 / 3.14159),
        }


# ---------------------------------------------------------------------------
# Depth-warp utilities (BackprojectDepth / Project3D)
# ---------------------------------------------------------------------------

class BackprojectDepth(nn.Module):
    """Unproject a depth map to 3D point cloud in camera coordinates."""

    def __init__(self, height: int, width: int) -> None:
        super().__init__()
        self.height = height
        self.width = width
        meshgrid = np.meshgrid(range(width), range(height), indexing="xy")
        id_coords = np.stack(meshgrid, axis=0).astype(np.float32)
        pix_coords = np.concatenate(
            [id_coords, np.ones((1, height, width), dtype=np.float32)], axis=0,
        )
        self.register_buffer(
            "pix_coords",
            torch.from_numpy(pix_coords).reshape(1, 3, height * width),
            persistent=False,
        )

    def forward(self, depth: Tensor, inv_K: Tensor) -> Tensor:
        B = depth.shape[0]
        inv_K_33 = inv_K[:, :3, :3] if inv_K.shape[-1] == 4 else inv_K
        pix = self.pix_coords.to(dtype=depth.dtype).expand(B, -1, -1)
        cam_points = torch.matmul(inv_K_33, pix)
        cam_points = depth.view(B, 1, -1) * cam_points
        ones = torch.ones(B, 1, self.height * self.width, device=depth.device, dtype=depth.dtype)
        return torch.cat([cam_points, ones], dim=1)


class Project3D(nn.Module):
    """Project 3D points onto a target camera to get pixel coordinates."""

    def __init__(self, height: int, width: int, eps: float = 1e-7) -> None:
        super().__init__()
        self.height = height
        self.width = width
        self.eps = eps

    def forward(self, points: Tensor, K: Tensor, T: Tensor) -> Tensor:
        P = torch.matmul(K, T)[:, :3, :]
        cam_points = torch.matmul(P, points)
        pix_coords = cam_points[:, :2, :] / (cam_points[:, 2:3, :] + self.eps)
        pix_coords = pix_coords.view(-1, 2, self.height, self.width)
        pix_coords = pix_coords.permute(0, 2, 3, 1)
        pix_coords[..., 0] /= self.width - 1
        pix_coords[..., 1] /= self.height - 1
        pix_coords = (pix_coords - 0.5) * 2
        return pix_coords


# ---------------------------------------------------------------------------
# Warp SSIM + depth-warp photometric loss
# ---------------------------------------------------------------------------

class WarpSSIM(nn.Module):
    """SSIM loss variant for depth-warp (3x3 pooling, Monodepth2 style)."""

    def __init__(self) -> None:
        super().__init__()
        self.mu_x_pool = nn.AvgPool2d(3, 1)
        self.mu_y_pool = nn.AvgPool2d(3, 1)
        self.sig_x_pool = nn.AvgPool2d(3, 1)
        self.sig_y_pool = nn.AvgPool2d(3, 1)
        self.sig_xy_pool = nn.AvgPool2d(3, 1)
        self.refl = nn.ReflectionPad2d(1)
        self.C1 = 0.01 ** 2
        self.C2 = 0.03 ** 2

    def forward(self, x: Tensor, y: Tensor) -> Tensor:
        x = self.refl(x)
        y = self.refl(y)
        mu_x = self.mu_x_pool(x)
        mu_y = self.mu_y_pool(y)
        sigma_x = self.sig_x_pool(x ** 2) - mu_x ** 2
        sigma_y = self.sig_y_pool(y ** 2) - mu_y ** 2
        sigma_xy = self.sig_xy_pool(x * y) - mu_x * mu_y
        SSIM_n = (2 * mu_x * mu_y + self.C1) * (2 * sigma_xy + self.C2)
        SSIM_d = (mu_x ** 2 + mu_y ** 2 + self.C1) * (sigma_x + sigma_y + self.C2)
        return torch.clamp((1 - SSIM_n / SSIM_d) / 2, 0, 1)


class DepthWarpPhotometricLoss(nn.Module):
    """Depth-warp cross-view photometric consistency loss.

    Warps source RGB to target view via rendered depth + camera poses,
    then computes SSIM + L1 to indirectly supervise depth quality.
    Auto-masking (Monodepth2) excludes static / occluded pixels.
    """

    def __init__(
        self,
        height: int = 448,
        width: int = 784,
        ssim_weight: float = 0.85,
        auto_mask: bool = True,
    ) -> None:
        super().__init__()
        self.ssim_weight = ssim_weight
        self.auto_mask = auto_mask
        self.height = height
        self.width = width
        self.backproject = BackprojectDepth(height, width)
        self.project = Project3D(height, width)
        self.ssim = WarpSSIM()

    def compute_reprojection_loss(self, pred: Tensor, target: Tensor) -> Tensor:
        abs_diff = torch.abs(target - pred)
        l1_loss = abs_diff.mean(1, True)
        ssim_loss = self.ssim(pred, target).mean(1, True)
        return self.ssim_weight * ssim_loss + (1 - self.ssim_weight) * l1_loss

    def forward(
        self,
        render_depth: Tensor,
        src_rgb: Tensor,
        tgt_rgb: Tensor,
        inv_K_src: Tensor,
        K_tgt: Tensor,
        T_src2tgt: Tensor,
    ) -> Tensor:
        cam_points = self.backproject(render_depth, inv_K_src)
        pix_coords = self.project(cam_points, K_tgt, T_src2tgt)
        warped_rgb = F.grid_sample(
            tgt_rgb, pix_coords, padding_mode="border", align_corners=True,
        )
        reprojection_loss = self.compute_reprojection_loss(warped_rgb, src_rgb)
        if self.auto_mask:
            identity_loss = self.compute_reprojection_loss(tgt_rgb, src_rgb)
            identity_loss += torch.randn_like(identity_loss) * 1e-5
            combined = torch.cat([identity_loss, reprojection_loss], dim=1)
            to_optimise, _ = torch.min(combined, dim=1)
        else:
            to_optimise = reprojection_loss.squeeze(1)
        return to_optimise.mean()
