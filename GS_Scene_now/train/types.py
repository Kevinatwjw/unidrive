from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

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
    static_ids_tensor: Tensor


@dataclass
class SceneEntry:
    scene_gs: dict[str, Tensor]
    dynamic_scene: dict[str, Tensor]


class SceneEntryProvider(Protocol):
    def __getitem__(self, key: tuple[int, int]) -> SceneEntry:
        ...


@dataclass
class RenderedView:
    b_idx: int
    t_idx: int
    v_idx: int
    w2c: Tensor
    K_cam: Tensor
    render_out: dict[str, Tensor]
    gt_rgb: Tensor
    pred_rgb: Tensor | None
    dense_pred_rgb: Tensor | None
    dense_enabled: Tensor
    dense_vs_render_l1: Tensor


@dataclass
class LossPack:
    total_loss: Tensor
    log_dict: dict[str, Tensor]
    weighted_loss_groups: dict[str, Tensor]


@dataclass
class ViewLossInputs:
    w2c: Tensor
    K_cam: Tensor
    pred_view: dict[str, Any]
    batch_view: dict[str, Any]
    mask_dict: dict[str, Tensor]
    mask_logs: dict[str, Tensor]
    render_out: dict[str, Tensor]
    gt_rgb: Tensor
    pred_rgb: Tensor | None
    dense_pred_rgb: Tensor | None
    dense_enabled: Tensor
    dense_vs_render_l1: Tensor


@dataclass
class ValidationBatchResult:
    metrics: dict[str, float]
    exported_anchor: bool
    gauss_counts: list[int]
    dyn_gauss_counts: list[int]
