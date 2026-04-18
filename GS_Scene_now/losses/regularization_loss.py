"""Geometry priors for occupancy-centric Gaussian training."""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .functional import binary_entropy


class GeometryPriorLoss(nn.Module):
    """Lightweight geometry priors for "fewer but stronger" gaussians.

    The active regularization intentionally avoids penalizing opacity itself.
    Instead it only suppresses pathological geometry:
    - overly large gaussians,
    - overly thick ground gaussians along z,
    - extreme anisotropy.
    """

    _GROUND_IDS: frozenset[int] = frozenset({11, 12, 13, 14, 17, 18, 19})

    def __init__(
        self,
        *,
        scale_upper_soft_weight: float = 0.02,
        ground_plane_flatten_weight: float = 0.05,
        anisotropy_extreme_weight: float = 0.01,
        scale_max_threshold: float = 0.28,
        ground_z_target: float = 0.035,
        anisotropy_max_ratio: float = 12.0,
    ) -> None:
        super().__init__()
        self.scale_upper_soft_weight = float(scale_upper_soft_weight)
        self.ground_plane_flatten_weight = float(ground_plane_flatten_weight)
        self.anisotropy_extreme_weight = float(anisotropy_extreme_weight)
        self.scale_max_threshold = float(scale_max_threshold)
        self.ground_z_target = float(ground_z_target)
        self.anisotropy_max_ratio = float(anisotropy_max_ratio)

    def forward(
        self,
        *,
        scales: Tensor,
        sem_ids: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        if scales.dim() != 2 or scales.shape[-1] != 3:
            raise ValueError(f"'scales' must be [N,3], got shape={tuple(scales.shape)}")

        scale_max = scales.max(dim=-1).values
        scale_min = scales.min(dim=-1).values.clamp(min=1e-6)

        loss_scale_upper = F.relu(scale_max - self.scale_max_threshold).square().mean()
        loss_anisotropy = F.relu((scale_max / scale_min) - self.anisotropy_max_ratio).square().mean()

        loss_ground_flat = scales.new_tensor(0.0)
        if sem_ids is not None and sem_ids.numel() > 0:
            sem_ids = sem_ids.long().reshape(-1)
            if scales.shape[0] % sem_ids.shape[0] == 0:
                repeat_factor = scales.shape[0] // sem_ids.shape[0]
                sem_ids = sem_ids.repeat_interleave(repeat_factor)
            if sem_ids.shape[0] == scales.shape[0]:
                ground_mask = torch.zeros_like(sem_ids, dtype=torch.bool)
                for cls_id in self._GROUND_IDS:
                    ground_mask |= sem_ids == cls_id
                if ground_mask.any():
                    ground_z = scales[ground_mask, 2]
                    loss_ground_flat = F.relu(ground_z - self.ground_z_target).square().mean()

        loss_reg = (
            self.scale_upper_soft_weight * loss_scale_upper
            + self.ground_plane_flatten_weight * loss_ground_flat
            + self.anisotropy_extreme_weight * loss_anisotropy
        )
        return {
            "loss_scale_upper_soft": loss_scale_upper,
            "loss_ground_plane_flatten": loss_ground_flat,
            "loss_anisotropy_extreme": loss_anisotropy,
            "loss_reg": loss_reg,
        }


class OpacityStabilizationLoss(nn.Module):
    """Trust-weighted lower-bound regularizer for the shared alpha path."""

    def __init__(self, alpha_floor: float = 0.35) -> None:
        super().__init__()
        self.alpha_floor = float(alpha_floor)

    def forward(
        self,
        *,
        opacity: Tensor,
        visible_mask: Tensor,
        active_mask: Tensor,
    ) -> Dict[str, Tensor]:
        if opacity.dim() == 1:
            opacity = opacity.unsqueeze(-1)
        if visible_mask.dim() == 1:
            visible_mask = visible_mask.unsqueeze(-1)
        if active_mask.dim() == 1:
            active_mask = active_mask.unsqueeze(-1)

        opacity = opacity.float()
        trust = visible_mask.float() * active_mask.float()

        deficit = F.relu(self.alpha_floor - opacity)
        denom = trust.sum().clamp(min=1.0)
        loss = (trust * deficit.square()).sum() / denom

        active_mean = (trust * opacity).sum() / denom
        collapse_ratio = (trust * (opacity < self.alpha_floor).float()).sum() / denom
        return {
            "loss_reg": loss,
            "opacity_active_mean": active_mean,
            "opacity_below_floor_ratio": collapse_ratio,
        }


class SkyOpacityStabilizationLoss(nn.Module):
    """StreetForward-style sky opacity stabilization on supervised sky regions."""

    def forward(
        self,
        *,
        sky_alpha: Tensor,
        sky_mask: Tensor,
    ) -> Dict[str, Tensor]:
        if sky_alpha.dim() == 3:
            sky_alpha = sky_alpha.unsqueeze(1)
        if sky_mask.dim() == 3:
            sky_mask = sky_mask.unsqueeze(1)

        weight = sky_mask.float()
        denom = weight.sum().clamp(min=1.0)
        loss = (weight * (1.0 - sky_alpha.float()).square()).sum() / denom
        alpha_mean = (weight * sky_alpha.float()).sum() / denom
        return {
            "loss_reg": loss,
            "sky_alpha_mean": alpha_mean,
        }


class FlatSurfaceRegularizationLoss(nn.Module):
    """Regularize flat semantic classes toward thin, up-aligned geometry."""

    _FLAT_IDS: frozenset[int] = frozenset({11, 12, 13, 14, 17, 18, 19})

    def __init__(
        self,
        *,
        up_align_weight: float = 0.05,
        vertical_extent_weight: float = 0.05,
        min_up_alignment: float = 0.75,
        max_vertical_extent: float = 0.08,
    ) -> None:
        super().__init__()
        self.up_align_weight = float(up_align_weight)
        self.vertical_extent_weight = float(vertical_extent_weight)
        self.min_up_alignment = float(min_up_alignment)
        self.max_vertical_extent = float(max_vertical_extent)

    def forward(
        self,
        *,
        up_alignment: Tensor,
        vertical_extent: Tensor,
        sem_ids: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        zero = up_alignment.new_tensor(0.0)
        if sem_ids is None or sem_ids.numel() == 0:
            return {
                "loss_reg": zero,
                "loss_up_align": zero,
                "loss_vertical_extent": zero,
            }

        sem_ids = sem_ids.long().reshape(-1)
        if up_alignment.shape[0] % sem_ids.shape[0] == 0:
            sem_ids = sem_ids.repeat_interleave(up_alignment.shape[0] // sem_ids.shape[0])
        if sem_ids.shape[0] != up_alignment.shape[0]:
            raise ValueError(
                f"FlatSurfaceRegularizationLoss shape mismatch: sem_ids={tuple(sem_ids.shape)} "
                f"vs up_alignment={tuple(up_alignment.shape)}"
            )

        flat_mask = torch.zeros_like(sem_ids, dtype=torch.bool)
        for cls_id in self._FLAT_IDS:
            flat_mask |= sem_ids == cls_id
        if not flat_mask.any():
            return {
                "loss_reg": zero,
                "loss_up_align": zero,
                "loss_vertical_extent": zero,
            }

        up_alignment = up_alignment.reshape(-1)
        vertical_extent = vertical_extent.reshape(-1)
        loss_up_align = F.relu(self.min_up_alignment - up_alignment[flat_mask]).square().mean()
        loss_vertical_extent = F.relu(
            vertical_extent[flat_mask] - self.max_vertical_extent
        ).square().mean()
        loss = self.up_align_weight * loss_up_align + self.vertical_extent_weight * loss_vertical_extent
        return {
            "loss_reg": loss,
            "loss_up_align": loss_up_align,
            "loss_vertical_extent": loss_vertical_extent,
        }


class SparsityRegularizationLoss(GeometryPriorLoss):
    """Backward-compatible alias kept for older imports."""


class OpacityEntropyLoss(nn.Module):
    """Entropy loss that encourages binary opacity decisions when needed."""

    def __init__(self, weight: float = 0.1) -> None:
        super().__init__()
        self.weight = weight

    def forward(self, opacity: Tensor) -> Tensor:
        if opacity.dim() == 2:
            opacity = opacity.squeeze(-1)
        entropy = binary_entropy(opacity)
        return self.weight * entropy.mean()


class DistortionLoss(nn.Module):
    """Mip-NeRF style distortion regularization."""

    def __init__(self, weight: float = 0.001) -> None:
        super().__init__()
        self.weight = weight

    def forward(
        self,
        weights: Tensor,
        midpoints: Tensor,
        intervals: Tensor,
    ) -> Tensor:
        dists = torch.abs(midpoints.unsqueeze(-1) - midpoints.unsqueeze(-2))
        weight_outer = weights.unsqueeze(-1) * weights.unsqueeze(-2)
        loss_distortion = (weight_outer * dists).sum(dim=(-2, -1))
        loss_interval = (weights * intervals).sum(dim=-1)
        loss = (loss_distortion + loss_interval).mean()
        return self.weight * loss


class PositionRegularizationLoss(nn.Module):
    """Anchor-offset regularization."""

    def __init__(self, weight: float = 0.1, max_offset: float = 0.5) -> None:
        super().__init__()
        self.weight = weight
        self.max_offset = max_offset

    def forward(
        self,
        xyz: Tensor,
        anchors: Tensor,
        voxel_size: float = 1.0,
    ) -> Tensor:
        offset = xyz - anchors
        offset_norm = torch.norm(offset, dim=-1)
        max_allowed = self.max_offset * voxel_size
        loss = F.relu(offset_norm - max_allowed).mean()
        return self.weight * loss
