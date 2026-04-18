"""Shared data types for the training pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch.nn as nn
from torch import Tensor


@dataclass
class PreparedBatch:
    raw_batch: dict[str, Any]
    coords: Tensor
    batch_idxs: Tensor
    sem_labels: Tensor
    bev_map: Tensor
    gt_images: Tensor
    sensor2ego: Tensor
    intrinsics: Tensor
    timestamps_us: Tensor | None
    timestamps_rel_sec: Tensor | None
    timestamps_dggt: Tensor | None
    ego2global: Tensor | None
    B: int
    T: int
    V: int
    H: int
    W: int
    device: Any


@dataclass
class ForwardOutputs:
    raw_model: nn.Module
    raw_outputs: dict[str, Any]
    gs_all: dict[str, Tensor]
    voxel_stats: dict[str, Tensor]
    frame_gs: list[dict[str, Tensor]]


@dataclass
class ViewContext:
    """All tensors needed to compute per-view losses."""
    w2c: Tensor
    K_cam: Tensor
    pred_view: dict[str, Any]
    batch_view: dict[str, Any]
    mask_dict: dict[str, Tensor]
    mask_logs: dict[str, Tensor]
    render_out: dict[str, Tensor]
    gt_rgb: Tensor
    pred_rgb: Tensor | None
    dense_pred_rgb: Tensor | None = None


@dataclass
class TrainStepConfig:
    """All hyperparameters for a single train step, populated from phase scheduler."""
    num_views_per_iter: int = 3
    semantic_dim: int = 20
    grad_accum_steps: int = 2
    struct_weight: float = 1.0
    render_weight: float = 1.0
    temporal_weight: float = 0.0
    temporal_dynamic_max_points: int = 1024
    render_max_distance: float = 90.0
    render_max_gaussians: int = 2400000
    sem_noise_rate: float = 0.0
    num_sem_classes: int = 20
    global_step: int = 0
    dyn_aux_every_n: int = 5
    epoch: int = 0
    train_render_use_budget_mask: bool = False
    train_render_budget_warmup_epochs: int = 0
    temporal_decay_enabled: bool = True
    dyn_tau_hi: float = 0.5
    dyn_tau_lo: float = 0.5
    static_crossframe_pool: bool = True
