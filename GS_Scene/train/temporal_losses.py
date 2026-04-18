"""Temporal consistency / scene-flow regularization losses.

These functions only produce raw Tensor losses; ``Criterion.compute_temporal_losses``
handles weighting and bundling.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from losses import LossBundle, Occ2GaussianCriterion


def dyn_mask_from_gs(gs: dict[str, Tensor], tau: float = 0.5) -> Tensor:
    """Per-Gaussian dynamic boolean mask from ``dyn_prob``."""
    if "dyn_prob" not in gs:
        raise KeyError("Missing 'dyn_prob' in frame gs.")
    return gs["dyn_prob"].squeeze(-1) >= tau


def dynamic_temporal_consistency_loss(
    frame_gs: list[dict[str, Tensor]],
    B: int,
    T: int,
    ego2global: Tensor | None,
    max_points: int = 1024,
) -> Tensor:
    """Tracking-lite cross-frame consistency: symmetric nearest-neighbor Chamfer."""
    if T < 2:
        raise ValueError("Temporal consistency loss requires T>=2.")
    if ego2global is None:
        raise KeyError("Missing ego2global for temporal consistency loss.")

    losses: list[Tensor] = []
    eps = 1e-8
    for b_idx in range(B):
        for t_idx in range(T - 1):
            fi0 = b_idx * T + t_idx
            fi1 = b_idx * T + (t_idx + 1)
            g0, g1 = frame_gs[fi0], frame_gs[fi1]
            dyn0, dyn1 = dyn_mask_from_gs(g0), dyn_mask_from_gs(g1)
            if not dyn0.any() or not dyn1.any():
                continue

            p0, p1 = g0["xyz"][dyn0], g1["xyz"][dyn1]
            if p0.shape[0] > max_points:
                p0 = p0[torch.randperm(p0.shape[0], device=p0.device)[:max_points]]
            if p1.shape[0] > max_points:
                p1 = p1[torch.randperm(p1.shape[0], device=p1.device)[:max_points]]

            src_e2g = ego2global[b_idx, t_idx]
            tgt_e2g_inv = torch.inverse(ego2global[b_idx, t_idx + 1])
            p0_h = F.pad(p0, (0, 1), value=1.0)
            p0_g = (src_e2g @ p0_h.T).T[:, :3]
            p0_tgt = (tgt_e2g_inv @ F.pad(p0_g, (0, 1), value=1.0).T).T[:, :3]

            d01 = torch.cdist(p0_tgt, p1).min(dim=1).values
            d10 = torch.cdist(p1, p0_tgt).min(dim=1).values
            losses.append(0.5 * (d01.mean() + d10.mean() + eps))

    if not losses:
        return frame_gs[0]["xyz"].new_tensor(0.0)
    return torch.stack(losses).mean()


def scene_flow_regularization(
    frame_gs: list[dict[str, Tensor]],
    B: int,
    T: int,
    ego2global: Tensor | None,
    max_points: int = 2048,
) -> Tensor:
    """Eulerian-Lagrangian scene flow regularization (class-centroid alignment + scale constraint)."""
    if T < 2 or ego2global is None:
        return frame_gs[0]["xyz"].new_tensor(0.0)

    losses: list[Tensor] = []
    for b_idx in range(B):
        for t_idx in range(T - 1):
            fi0 = b_idx * T + t_idx
            fi1 = b_idx * T + (t_idx + 1)
            g0, g1 = frame_gs[fi0], frame_gs[fi1]
            dyn0, dyn1 = dyn_mask_from_gs(g0), dyn_mask_from_gs(g1)
            if not dyn0.any() or not dyn1.any():
                continue

            cls0, cls1 = g0["_sem_ids"][dyn0], g1["_sem_ids"][dyn1]
            xyz0, xyz1 = g0["xyz"][dyn0], g1["xyz"][dyn1]
            e2g_t0, e2g_t1 = ego2global[b_idx, t_idx], ego2global[b_idx, t_idx + 1]
            xyz0_g = (e2g_t0 @ F.pad(xyz0, (0, 1), value=1.0).T).T[:, :3]
            xyz1_g = (e2g_t1 @ F.pad(xyz1, (0, 1), value=1.0).T).T[:, :3]

            shared_cls = set(cls0.unique().tolist()) & set(cls1.unique().tolist())
            for c in shared_cls:
                c0 = xyz0_g[cls0 == c].mean(dim=0)
                c1 = xyz1_g[cls1 == c].mean(dim=0)
                losses.append((c0 - c1).pow(2).sum())

            if "scale" in g0:
                dyn_scale = g0["scale"][dyn0]
                losses.append(0.1 * F.relu(dyn_scale - 1.0).mean())

    if not losses:
        return frame_gs[0]["xyz"].new_tensor(0.0)
    return torch.stack(losses).mean()


def compute_temporal_bundle(
    criterion: Occ2GaussianCriterion,
    raw_items: dict[str, Tensor],
    diagnostics: dict[str, Tensor] | None = None,
) -> LossBundle:
    """Wrap ``criterion.compute_temporal_losses``; returns empty bundle for empty input."""
    if not raw_items:
        reference = next(iter(diagnostics.values())) if diagnostics else torch.tensor(0.0)
        return LossBundle.empty(reference, name="temporal")
    return criterion.compute_temporal_losses(raw_items, diagnostics)
