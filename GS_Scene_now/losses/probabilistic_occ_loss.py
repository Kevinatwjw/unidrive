"""Probabilistic occupancy and count-floor losses."""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class ProbabilisticOccupancyLoss(nn.Module):
    """Backward-compatible lightweight occupancy/semantic loss."""

    def __init__(
        self,
        *,
        occ_weight: float = 1.0,
        sem_weight: float = 1.0,
        ignore_index: int = 0,
    ) -> None:
        super().__init__()
        self.occ_weight = occ_weight
        self.sem_weight = sem_weight
        self.ignore_index = ignore_index

    def forward(
        self,
        voxel_prob: Tensor,
        voxel_sem: Tensor,
        voxel_label: Tensor,
        **_: Tensor,
    ) -> Dict[str, Tensor]:
        valid = voxel_label != self.ignore_index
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
                    ignore_index=self.ignore_index,
                )
        else:
            loss_sem = voxel_sem.new_tensor(0.0)

        total = self.occ_weight * loss_occ + self.sem_weight * loss_sem
        return {
            "loss_prob_total": total,
            "loss_prob_occ": loss_occ,
            "loss_prob_sem": loss_sem,
        }


class SemanticQuotaLoss(nn.Module):
    """Unified occupancy + semantic + count-floor loss."""

    def __init__(
        self,
        *,
        occ_weight: float = 1.0,
        sem_weight: float = 0.8,
        quota_weight: float = 0.18,
        ignore_index: int = 0,
        tau_active: float = 0.25,
        temperature: float = 0.08,
    ) -> None:
        super().__init__()
        self.occ_weight = float(occ_weight)
        self.sem_weight = float(sem_weight)
        self.quota_weight = float(quota_weight)
        self.ignore_index = int(ignore_index)
        self.tau_active = float(tau_active)
        self.temperature = float(temperature)

    def forward(
        self,
        voxel_prob: Tensor,
        voxel_sem: Tensor,
        voxel_label: Tensor,
        importance: Optional[Tensor] = None,
        soft_count_keep: Optional[Tensor] = None,
        soft_count_floor: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        valid = voxel_label != self.ignore_index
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
                    ignore_index=self.ignore_index,
                )
        else:
            loss_sem = voxel_sem.new_tensor(0.0)

        loss_count_floor = voxel_prob.new_tensor(0.0)
        loss_count_ceiling = voxel_prob.new_tensor(0.0)
        effective_count_mean = voxel_prob.new_tensor(0.0)
        soft_count_keep_mean = voxel_prob.new_tensor(0.0)
        soft_count_floor_mean = voxel_prob.new_tensor(0.0)

        if importance is not None and soft_count_floor is not None and valid.any():
            active = torch.sigmoid((importance.squeeze(-1) - self.tau_active) / self.temperature)
            effective_count = active.sum(dim=-1)
            floor = soft_count_floor.squeeze(-1)
            keep_target = (
                soft_count_keep.squeeze(-1)
                if soft_count_keep is not None
                else floor
            )
            loss_count_floor = F.relu(floor[valid] - effective_count[valid]).mean()
            loss_count_ceiling = F.relu(effective_count[valid] - keep_target[valid]).mean()
            effective_count_mean = effective_count[valid].mean()
            soft_count_floor_mean = floor[valid].mean()
            if soft_count_keep is not None:
                soft_count_keep_mean = keep_target[valid].mean()
            else:
                soft_count_keep_mean = soft_count_floor_mean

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


class SparseGaussianFitLoss(SemanticQuotaLoss):
    """Backward-compatible alias for the unified semantic quota loss."""
