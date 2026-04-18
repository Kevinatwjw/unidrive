"""3D structural regularization and supervision losses.

Consolidates all voxel-space / primitive-space structural losses:
- GeometryPriorLoss: scale upper bound, ground flatten, anisotropy
- FlatSurfaceRegularizationLoss: flat-class up-alignment + vertical extent
- OpacityStabilizationLoss: StreetForward-style ||1-alpha||^2
- SkyOpacityStabilizationLoss: sky region alpha -> 1
- SemanticQuotaLoss: occupancy + semantic CE + count quota
- DynSupervisionLoss: 2D teacher mask -> per-Gaussian dyn_logits
- lift_2d_mask_to_gaussians: helper to project 3D Gaussians onto 2D masks
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


# ---------------------------------------------------------------------------
# Geometry priors (scale / anisotropy / ground flatten)
# ---------------------------------------------------------------------------

class GeometryPriorLoss(nn.Module):
    """Lightweight geometry priors for "fewer but stronger" Gaussians.

    Sub-weights are hardcoded; the caller controls overall scale via
    ``struct_shape`` in ``LossConfig``.
    """

    _GROUND_IDS: frozenset[int] = frozenset({11, 12, 13, 14, 17, 18, 19})
    _SCALE_UPPER_W: float = 0.02
    _GROUND_FLATTEN_W: float = 0.05
    _ANISOTROPY_W: float = 0.01
    _SCALE_MAX_THRESH: float = 0.28
    _GROUND_Z_TARGET: float = 0.035
    _ANISO_MAX_RATIO: float = 12.0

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

        loss_scale_upper = F.relu(scale_max - self._SCALE_MAX_THRESH).square().mean()
        loss_anisotropy = F.relu(
            (scale_max / scale_min) - self._ANISO_MAX_RATIO,
        ).square().mean()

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
                    loss_ground_flat = F.relu(
                        ground_z - self._GROUND_Z_TARGET,
                    ).square().mean()

        loss_reg = (
            self._SCALE_UPPER_W * loss_scale_upper
            + self._GROUND_FLATTEN_W * loss_ground_flat
            + self._ANISOTROPY_W * loss_anisotropy
        )
        return {
            "loss_scale_upper_soft": loss_scale_upper,
            "loss_ground_plane_flatten": loss_ground_flat,
            "loss_anisotropy_extreme": loss_anisotropy,
            "loss_reg": loss_reg,
        }


# ---------------------------------------------------------------------------
# Flat-surface regularization
# ---------------------------------------------------------------------------

class FlatSurfaceRegularizationLoss(nn.Module):
    """Regularize flat semantic classes toward thin, up-aligned geometry.

    Sub-weights are hardcoded; caller controls overall scale via
    ``struct_flat_surface`` in ``LossConfig``.
    """

    _FLAT_IDS: frozenset[int] = frozenset({11, 12, 13, 14, 17, 18, 19})
    _UP_ALIGN_W: float = 0.05
    _VERT_EXTENT_W: float = 0.05
    _MIN_UP_ALIGN: float = 0.75
    _MAX_VERT_EXTENT: float = 0.08

    def forward(
        self,
        *,
        up_alignment: Tensor,
        vertical_extent: Tensor,
        sem_ids: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        zero = up_alignment.new_tensor(0.0)
        if sem_ids is None or sem_ids.numel() == 0:
            return {"loss_reg": zero, "loss_up_align": zero, "loss_vertical_extent": zero}

        sem_ids = sem_ids.long().reshape(-1)
        if up_alignment.shape[0] % sem_ids.shape[0] == 0:
            sem_ids = sem_ids.repeat_interleave(up_alignment.shape[0] // sem_ids.shape[0])
        if sem_ids.shape[0] != up_alignment.shape[0]:
            raise ValueError(
                f"Shape mismatch: sem_ids={tuple(sem_ids.shape)} "
                f"vs up_alignment={tuple(up_alignment.shape)}"
            )

        flat_mask = torch.zeros_like(sem_ids, dtype=torch.bool)
        for cls_id in self._FLAT_IDS:
            flat_mask |= sem_ids == cls_id
        if not flat_mask.any():
            return {"loss_reg": zero, "loss_up_align": zero, "loss_vertical_extent": zero}

        up_alignment = up_alignment.reshape(-1)
        vertical_extent = vertical_extent.reshape(-1)
        loss_up_align = F.relu(self._MIN_UP_ALIGN - up_alignment[flat_mask]).square().mean()
        loss_vert = F.relu(vertical_extent[flat_mask] - self._MAX_VERT_EXTENT).square().mean()
        loss = self._UP_ALIGN_W * loss_up_align + self._VERT_EXTENT_W * loss_vert
        return {"loss_reg": loss, "loss_up_align": loss_up_align, "loss_vertical_extent": loss_vert}


# ---------------------------------------------------------------------------
# Opacity stabilization (StreetForward Eq. 7)
# ---------------------------------------------------------------------------

class OpacityStabilizationLoss(nn.Module):
    """StreetForward-style opacity stabilization.

    L_alpha = (1/|V|) * sum_{k in V} w_k * ||1 - alpha_k||^2

    Encourages visible Gaussians to maintain high opacity, preventing
    opacity collapse.  ``alpha_floor`` is a diagnostic threshold only.
    """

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
        denom = trust.sum().clamp(min=1.0)
        loss = (trust * (1.0 - opacity).square()).sum() / denom
        active_mean = (trust * opacity).sum() / denom
        collapse_ratio = (trust * (opacity < self.alpha_floor).float()).sum() / denom
        return {
            "loss_reg": loss,
            "opacity_active_mean": active_mean,
            "opacity_below_floor_ratio": collapse_ratio,
        }


class SkyOpacityStabilizationLoss(nn.Module):
    """Sky region opacity: encourage alpha -> 1 where sky_mask == 1."""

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
        return {"loss_reg": loss, "sky_alpha_mean": alpha_mean}


# ---------------------------------------------------------------------------
# Semantic quota (occupancy + semantic CE + count floor/ceiling)
# ---------------------------------------------------------------------------

_IGNORE_INDEX: int = 0


class SemanticQuotaLoss(nn.Module):
    """Unified occupancy + semantic + count-floor loss.

    Combines:
      - Binary occupancy CE (voxel occupied / free)
      - Semantic CE on occupied voxels
      - Quota floor / ceiling on effective gaussian count per voxel
    """

    def __init__(
        self,
        *,
        occ_weight: float = 1.0,
        sem_weight: float = 0.8,
        quota_weight: float = 0.18,
        tau_active: float = 0.25,
        temperature: float = 0.08,
    ) -> None:
        super().__init__()
        self.occ_weight = float(occ_weight)
        self.sem_weight = float(sem_weight)
        self.quota_weight = float(quota_weight)
        self.tau_active = float(tau_active)
        self.temperature = float(temperature)

    def forward(
        self,
        voxel_prob: Tensor,
        voxel_sem: Tensor,
        voxel_label: Tensor,
        importance: Optional[Tensor] = None,
        keep_ratio: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        valid = voxel_label != _IGNORE_INDEX
        occ_target = valid.float().unsqueeze(-1)

        with torch.amp.autocast("cuda", enabled=False):
            loss_occ = F.binary_cross_entropy(
                voxel_prob.float().clamp(1e-6, 1.0 - 1e-6),
                occ_target.float(),
            )

        if valid.any():
            with torch.amp.autocast("cuda", enabled=False):
                loss_sem = F.cross_entropy(
                    voxel_sem[valid].float(),
                    voxel_label[valid].long(),
                    ignore_index=_IGNORE_INDEX,
                )
        else:
            loss_sem = voxel_sem.new_tensor(0.0)

        loss_count_floor = voxel_prob.new_tensor(0.0)
        loss_count_ceiling = voxel_prob.new_tensor(0.0)
        effective_count_mean = voxel_prob.new_tensor(0.0)
        soft_count_keep_mean = voxel_prob.new_tensor(0.0)
        soft_count_floor_mean = voxel_prob.new_tensor(0.0)

        if importance is not None and keep_ratio is not None and valid.any():
            active = torch.sigmoid(
                (importance.squeeze(-1) - self.tau_active) / self.temperature,
            )
            effective_count = active.sum(dim=-1)
            K = int(importance.shape[1])
            keep_target = (1.0 + (float(K) - 1.0) * keep_ratio.squeeze(-1)).clamp(
                1.0, float(K)
            )
            floor = keep_target
            loss_count_floor = F.relu(floor[valid] - effective_count[valid]).mean()
            loss_count_ceiling = F.relu(effective_count[valid] - keep_target[valid]).mean()
            effective_count_mean = effective_count[valid].mean()
            soft_count_floor_mean = floor[valid].mean()
            soft_count_keep_mean = keep_target[valid].mean()

        total = (
            self.occ_weight * loss_occ
            + self.sem_weight * loss_sem
            + self.quota_weight * (loss_count_floor + loss_count_ceiling)
        )
        return {
            "loss_prob_total": total,
            "loss_prob_occ": loss_occ,
            "loss_prob_sem": loss_sem,
            "loss_quota": loss_count_floor + loss_count_ceiling,
            "loss_quota_floor": loss_count_floor,
            "loss_quota_ceiling": loss_count_ceiling,
            "quota/effective_count_mean": effective_count_mean,
            "quota/soft_count_keep_mean": soft_count_keep_mean,
            "quota/soft_count_floor_mean": soft_count_floor_mean,
        }


# ---------------------------------------------------------------------------
# Dynamic supervision (2D teacher -> 3D Gaussian)
# ---------------------------------------------------------------------------

def _focal_bce(
    logits: Tensor,
    targets: Tensor,
    gamma: float = 2.0,
    pos_weight: float = 3.0,
) -> Tensor:
    """Focal BCE for heavily imbalanced dynamic/static labels."""
    bce = F.binary_cross_entropy_with_logits(
        logits,
        targets,
        reduction="none",
        pos_weight=logits.new_tensor(pos_weight),
    )
    pt = torch.exp(-bce)
    return ((1.0 - pt) ** gamma * bce).mean()


@torch.no_grad()
def lift_2d_mask_to_gaussians(
    gs_xyz: Tensor,
    dynamic_mask: Tensor,
    intrinsics: Tensor,
    sensor2ego: Tensor,
) -> Tensor:
    """Project 3D Gaussians onto each camera, sample 2D teacher mask.

    Multi-view max-vote: any camera projection landing on a dynamic pixel
    marks that Gaussian as dynamic.  Runs under no_grad.

    Returns:
        dyn_target: [M, 1] float in {0, 1}
    """
    M = gs_xyz.shape[0]
    device = gs_xyz.device
    V, H, W = dynamic_mask.shape
    votes = torch.zeros(M, device=device, dtype=torch.float32)

    for v in range(V):
        c2e = sensor2ego[v]
        R_c2e = c2e[:3, :3]
        t_c2e = c2e[:3, 3]
        R_e2c = R_c2e.T
        t_e2c = -(R_c2e.T @ t_c2e)

        pts_cam = gs_xyz @ R_e2c.T + t_e2c.unsqueeze(0)
        z = pts_cam[:, 2]
        valid = z > 0.1
        if not valid.any():
            continue

        K = intrinsics[v]
        uv = pts_cam[valid] @ K.T
        u = uv[:, 0] / uv[:, 2]
        vv = uv[:, 1] / uv[:, 2]
        u_norm = (u / (W - 1)) * 2.0 - 1.0
        v_norm = (vv / (H - 1)) * 2.0 - 1.0
        in_frame = (u_norm >= -1.0) & (u_norm <= 1.0) & (v_norm >= -1.0) & (v_norm <= 1.0)
        if not in_frame.any():
            continue

        grid = torch.stack([u_norm[in_frame], v_norm[in_frame]], dim=-1).view(1, 1, -1, 2)
        dyn_map_v = dynamic_mask[v].unsqueeze(0).unsqueeze(0).float()
        sampled = F.grid_sample(
            dyn_map_v, grid, mode="nearest", padding_mode="zeros", align_corners=True,
        ).view(-1)

        valid_idx = torch.where(valid)[0]
        in_frame_idx = valid_idx[in_frame]
        votes[in_frame_idx] = torch.maximum(votes[in_frame_idx], sampled)

    return votes.unsqueeze(-1)


class DynSupervisionLoss(nn.Module):
    """Per-Gaussian dynamic supervision via lifted 2D teacher masks.

    Uses focal BCE to handle heavy class imbalance (dynamic ~5-15%).
    """

    def __init__(self, gamma: float = 2.0, pos_weight: float = 3.0) -> None:
        super().__init__()
        self.gamma = float(gamma)
        self.pos_weight = float(pos_weight)

    def forward(
        self,
        dyn_logits: Tensor,
        dyn_target: Tensor,
        valid_mask: Tensor | None = None,
    ) -> Tensor:
        if dyn_logits.shape[0] == 0:
            return dyn_logits.new_tensor(0.0)

        logits = dyn_logits.float()
        target = dyn_target.float()
        if valid_mask is not None:
            mask = valid_mask.bool()
            if not mask.any():
                return dyn_logits.new_tensor(0.0)
            logits = logits[mask]
            target = target[mask]

        return _focal_bce(logits, target, gamma=self.gamma, pos_weight=self.pos_weight)
