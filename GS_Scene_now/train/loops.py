"""训练与验证循环：train_step / validate_epoch 及其轻量辅助逻辑。"""

from __future__ import annotations

import logging
import random
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from losses import LossBundle, Occ2GaussianCriterion
from utils.aggregator import (
    STATIC_SEMANTIC_IDS,
    compute_lifespan_loss,
    is_static_semantic,
)
from utils.metrics import ValidationMetrics
from utils.result_export import ValidationResultExporter

from .batch import prepare_train_batch, prepare_val_batch
from .rendering import render_gaussians
from .scene_assembly import (
    assemble_scene_for_render,
    decouple_frame_gs,
    extract_dynamic_only_gs,
)
from .runtime import ego2camera_w2c
from .types import ForwardOutputs, PreparedBatch, ViewLossInputs

logger = logging.getLogger("train")

_PIXEL_GRID_CACHE: dict[tuple[int, int, str, str], Tensor] = {}


def _rgb_stage_enabled(epoch_idx: int, start_epoch: int) -> bool:
    """Interpret rgb_pass_start_epoch as 1-based for config readability."""
    return (epoch_idx + 1) >= max(int(start_epoch), 1)


def _use_dense_rgb_decoder(raw_model: nn.Module, mode: str, split: str) -> bool:
    """判断当前 split 是否启用 dense RGB decoder。"""
    if not getattr(raw_model, "use_dense_color_decoder", False):
        return False
    if getattr(raw_model, "dense_color_decoder", None) is None:
        return False
    if mode == "train_only":
        return split == "train"
    return split in {"train", "val"}


def _predict_dense_rgb_view(
    raw_model: nn.Module,
    raw_outputs: dict[str, Tensor],
    render_out: dict[str, Tensor],
    b_idx: int,
    v_idx: int,
) -> Tensor | None:
    """使用 image-aligned dense decoder 预测目标视角 RGB。

    支持两种模式:
    - DPT 多层融合: 使用 raw_outputs["rgb_ref_feat_layers"]
    - 单层 fallback: 使用 raw_outputs["rgb_ref_feat_2d"]
    """
    if "rgb" not in render_out:
        return None

    coarse_rgb = render_out["rgb"].unsqueeze(0)
    depth = render_out["depth"].unsqueeze(0).detach()
    alpha = render_out.get(
        "alpha", torch.ones_like(render_out["depth"]),
    ).unsqueeze(0).detach()
    semantic_logits = render_out["semantic"].unsqueeze(0).detach()
    render_normal = render_out["render_normal"].unsqueeze(0).detach()

    ref_feat_layers = raw_outputs.get("rgb_ref_feat_layers")
    ref_feat_2d = raw_outputs.get("rgb_ref_feat_2d")

    multi_layer_feats = None
    image_feat = None

    if ref_feat_layers is not None:
        multi_layer_feats = [
            layer[b_idx, v_idx].unsqueeze(0) for layer in ref_feat_layers
        ]
    elif ref_feat_2d is not None:
        image_feat = ref_feat_2d[b_idx, v_idx].permute(2, 0, 1).unsqueeze(0)
    else:
        return None

    return raw_model.dense_color_decoder(
        coarse_rgb=coarse_rgb,
        depth=depth,
        alpha=alpha,
        semantic_logits=semantic_logits,
        render_normal=render_normal,
        image_feat=image_feat,
        multi_layer_feats=multi_layer_feats,
    )


def _dynamic_temporal_consistency_loss(
    frame_gs: list[dict[str, Tensor]],
    B: int,
    T: int,
    static_ids_tensor: Tensor,
    ego2global: Tensor | None,
    max_points: int = 1024,
) -> Tensor:
    """轻量跨帧动态一致性（tracking-lite）。"""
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
            g0 = frame_gs[fi0]
            g1 = frame_gs[fi1]
            dyn0 = ~is_static_semantic(g0["_sem_ids"], static_ids_tensor)
            dyn1 = ~is_static_semantic(g1["_sem_ids"], static_ids_tensor)
            if not dyn0.any() or not dyn1.any():
                continue

            p0 = g0["xyz"][dyn0]
            p1 = g1["xyz"][dyn1]
            if p0.shape[0] > max_points:
                idx0 = torch.randperm(p0.shape[0], device=p0.device)[:max_points]
                p0 = p0[idx0]
            if p1.shape[0] > max_points:
                idx1 = torch.randperm(p1.shape[0], device=p1.device)[:max_points]
                p1 = p1[idx1]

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


def _scene_flow_regularization(
    frame_gs: list[dict[str, Tensor]],
    B: int,
    T: int,
    static_ids_tensor: Tensor,
    ego2global: Tensor | None,
    max_points: int = 2048,
) -> Tensor:
    """OCC-centric Eulerian-Lagrangian 场景流正则化。"""
    if T < 2 or ego2global is None:
        return frame_gs[0]["xyz"].new_tensor(0.0)

    losses: list[Tensor] = []
    for b_idx in range(B):
        for t_idx in range(T - 1):
            fi0 = b_idx * T + t_idx
            fi1 = b_idx * T + (t_idx + 1)
            g0, g1 = frame_gs[fi0], frame_gs[fi1]
            dyn0 = ~is_static_semantic(g0["_sem_ids"], static_ids_tensor)
            dyn1 = ~is_static_semantic(g1["_sem_ids"], static_ids_tensor)
            if not dyn0.any() or not dyn1.any():
                continue

            cls0 = g0["_sem_ids"][dyn0]
            cls1 = g1["_sem_ids"][dyn1]
            xyz0 = g0["xyz"][dyn0]
            xyz1 = g1["xyz"][dyn1]

            e2g_t0 = ego2global[b_idx, t_idx]
            e2g_t1 = ego2global[b_idx, t_idx + 1]
            xyz0_g = (e2g_t0 @ F.pad(xyz0, (0, 1), value=1.0).T).T[:, :3]
            xyz1_g = (e2g_t1 @ F.pad(xyz1, (0, 1), value=1.0).T).T[:, :3]

            shared_cls = set(cls0.unique().tolist()) & set(cls1.unique().tolist())
            for c in shared_cls:
                m0 = cls0 == c
                m1 = cls1 == c
                c0 = xyz0_g[m0].mean(dim=0)
                c1 = xyz1_g[m1].mean(dim=0)
                losses.append((c0 - c1).pow(2).sum())

            if "scale" in g0:
                dyn_scale = g0["scale"][dyn0]
                scale_pen = F.relu(dyn_scale - 1.0).mean()
                losses.append(0.1 * scale_pen)

    if not losses:
        return frame_gs[0]["xyz"].new_tensor(0.0)
    return torch.stack(losses).mean()


def _apply_semantic_dropout(
    sem_labels: Tensor,
    batch_idxs: Tensor,
    coords: Tensor,
    noise_rate: float,
    num_classes: int,
    voxel_size: float,
    origin: Tensor,
) -> Tensor:
    """Curriculum + Spatial-Aware 语义 Dropout。"""
    device = sem_labels.device
    N = sem_labels.shape[0]

    noise_prob = torch.full((N,), noise_rate, device=device)

    origin_xy = origin[:2].to(coords.dtype).to(device)
    centers_xy = (coords[:, :2].float() + 0.5) * voxel_size + origin_xy
    dist = torch.linalg.norm(centers_xy, dim=-1)
    dist_factor = torch.clamp((dist - 20.0) / 40.0, 0.0, 1.0)
    noise_prob = noise_prob + noise_rate * 0.5 * dist_factor
    noise_prob = noise_prob.clamp(max=0.3)

    noise_mask = torch.rand(N, device=device) < noise_prob
    rand_labels = torch.randint(0, num_classes, (N,), device=device)
    return torch.where(noise_mask, rand_labels, sem_labels)


def _build_occ_coverable_mask(
    *,
    sensor2ego: Tensor,
    intrinsics: Tensor,
    image_hw: tuple[int, int],
    pixels_cache: dict[tuple[int, int, str, str], Tensor] | None = None,
    occ_min: tuple[float, float, float] = (-40.0, -40.0, -1.0),
    occ_max: tuple[float, float, float] = (40.0, 40.0, 5.4),
) -> Tensor:
    """Return [1,1,H,W] mask for rays intersecting the occupancy support box."""
    H, W = image_hw
    device = sensor2ego.device
    dtype = sensor2ego.dtype

    if pixels_cache is None:
        pixels_cache = _PIXEL_GRID_CACHE
    cache_key = (H, W, str(device), str(dtype))
    pixels = pixels_cache.get(cache_key)
    if pixels is None:
        ys, xs = torch.meshgrid(
            torch.arange(H, device=device, dtype=dtype) + 0.5,
            torch.arange(W, device=device, dtype=dtype) + 0.5,
            indexing="ij",
        )
        pixels = torch.stack((xs, ys, torch.ones_like(xs)), dim=-1).reshape(-1, 3)
        pixels_cache[cache_key] = pixels
    K_inv = torch.inverse(intrinsics.to(dtype))
    dirs_cam = (K_inv @ pixels.T).T
    dirs_ego = (sensor2ego[:3, :3].to(dtype) @ dirs_cam.T).T
    origin = sensor2ego[:3, 3].to(dtype).unsqueeze(0)

    bounds_min = torch.tensor(occ_min, device=device, dtype=dtype).unsqueeze(0)
    bounds_max = torch.tensor(occ_max, device=device, dtype=dtype).unsqueeze(0)
    eps = torch.tensor(1e-6, device=device, dtype=dtype)
    dir_abs = dirs_ego.abs()
    parallel = dir_abs < eps
    safe_dirs = torch.where(parallel, torch.ones_like(dirs_ego), dirs_ego)

    t0 = (bounds_min - origin) / safe_dirs
    t1 = (bounds_max - origin) / safe_dirs
    t_near = torch.minimum(t0, t1).amax(dim=-1)
    t_far = torch.maximum(t0, t1).amin(dim=-1)
    outside_parallel = parallel & ((origin < bounds_min) | (origin > bounds_max))
    hits = (t_far >= torch.clamp(t_near, min=0.0)) & (t_far > 0.0) & (~outside_parallel.any(dim=-1))
    return hits.reshape(1, 1, H, W).float()


def _build_rgb_supervision_masks(
    *,
    batch: dict[str, Any],
    b_idx: int,
    t_idx: int,
    v_idx: int,
    sensor2ego: Tensor,
    intrinsics: Tensor,
    image_hw: tuple[int, int],
    device: torch.device,
    occ_mask_cache: dict[tuple[int, int, int], Tensor] | None = None,
    pixels_cache: dict[tuple[int, int, str, str], Tensor] | None = None,
    criterion: Occ2GaussianCriterion | None = None,
    ignore_sky_in_rgb: bool = True,
    ignore_outside_occ_in_rgb: bool = True,
    use_occ_coverable_mask: bool = True,
) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
    if criterion is not None:
        ignore_sky_in_rgb = bool(criterion.config.ignore_sky_in_rgb)
        ignore_outside_occ_in_rgb = bool(criterion.config.ignore_outside_occ_in_rgb)
        use_occ_coverable_mask = bool(criterion.config.use_occ_coverable_mask)

    occ_mask: Tensor
    cache_key = (b_idx, t_idx, v_idx)
    if use_occ_coverable_mask and occ_mask_cache is not None and cache_key in occ_mask_cache:
        occ_mask = occ_mask_cache[cache_key]
    else:
        occ_mask = _build_occ_coverable_mask(
            sensor2ego=sensor2ego,
            intrinsics=intrinsics,
            image_hw=image_hw,
            pixels_cache=pixels_cache,
        ) if use_occ_coverable_mask else torch.ones(
            (1, 1, image_hw[0], image_hw[1]),
            device=device,
            dtype=intrinsics.dtype,
        )
        if occ_mask_cache is not None and use_occ_coverable_mask:
            occ_mask_cache[cache_key] = occ_mask

    supervision_mask = occ_mask
    sky_ratio = torch.tensor(0.0, device=device)
    outside_occ_ratio = (1.0 - occ_mask.mean()).detach()
    if "sky_mask" in batch and ignore_sky_in_rgb:
        sky = batch["sky_mask"][b_idx, t_idx, v_idx].unsqueeze(0).unsqueeze(0).to(device=device, dtype=occ_mask.dtype)
        sky_ratio = sky.mean().detach()
        supervision_mask = supervision_mask * (1.0 - sky)

    if not ignore_outside_occ_in_rgb:
        supervision_mask = torch.ones_like(supervision_mask)
        outside_occ_ratio = torch.tensor(0.0, device=device)

    anchor_mask = torch.zeros_like(supervision_mask)
    if t_idx == 0:
        anchor_mask = supervision_mask.clone()
        if "dynamic_mask" in batch:
            dynamic = batch["dynamic_mask"][b_idx, t_idx, v_idx].unsqueeze(0).unsqueeze(0).to(
                device=device,
                dtype=supervision_mask.dtype,
            )
            anchor_mask = anchor_mask * (1.0 - dynamic)

    logs = {
        "mask/rgb_valid_ratio": supervision_mask.mean().detach(),
        "mask/anchor_valid_ratio": anchor_mask.mean().detach(),
        "mask/sky_ratio": sky_ratio,
        "mask/outside_occ_ratio": outside_occ_ratio,
    }
    return supervision_mask, anchor_mask, logs


def _prepare_reference_inputs(
    prepared: PreparedBatch,
    raw_model: nn.Module,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    ref_images_arg = None
    ref_cameras_arg = None
    ref_intrinsics_arg = None
    ref_sky_masks_arg = None
    precomputed_img_feat = None

    if getattr(raw_model, "enable_rgb", False) and prepared.gt_images is not None:
        ref_images_arg = prepared.gt_images[:, 0, :, :, :, :]
        ref_s2e = prepared.sensor2ego[:, 0, :, :, :]
        ref_cameras_arg = torch.inverse(ref_s2e)

        ref_K = prepared.intrinsics[:, 0, :, :, :]
        ref_K_4x4 = torch.eye(4, device=prepared.device, dtype=ref_K.dtype)
        ref_K_4x4 = ref_K_4x4.unsqueeze(0).unsqueeze(0).expand(prepared.B, prepared.V, -1, -1).clone()
        ref_K_4x4[:, :, :3, :3] = ref_K
        ref_intrinsics_arg = ref_K_4x4
        sky_mask = prepared.raw_batch.get("sky_mask")
        if sky_mask is not None:
            ref_sky_masks_arg = sky_mask[:, 0].to(prepared.device)

        if raw_model.rgb_encoder is not None and raw_model.rgb_encoder.fully_frozen:
            with torch.no_grad():
                precomputed_img_feat, *_ = raw_model.rgb_encoder(
                    ref_images_arg.to(prepared.device),
                    return_backbone_features=False,
                )
                precomputed_img_feat = precomputed_img_feat.detach()
            torch.cuda.empty_cache()

    return ref_images_arg, ref_cameras_arg, ref_intrinsics_arg, ref_sky_masks_arg, precomputed_img_feat


def prepare_forward_outputs(
    model: nn.Module,
    prepared: PreparedBatch,
    *,
    sem_input: Tensor,
) -> ForwardOutputs:
    raw_model = model.module if isinstance(model, DDP) else model
    ref_images_arg, ref_cameras_arg, ref_intrinsics_arg, ref_sky_masks_arg, precomputed_img_feat = _prepare_reference_inputs(
        prepared,
        raw_model,
    )
    raw_outputs = model(
        sem_ids=sem_input,
        coords=prepared.coords,
        bev_map=prepared.bev_map,
        batch_idxs=prepared.batch_idxs,
        ref_images=ref_images_arg,
        ref_cameras=ref_cameras_arg,
        ref_intrinsics=ref_intrinsics_arg,
        ref_sky_masks=ref_sky_masks_arg,
        ego2global=prepared.ego2global,
        T=prepared.T,
        precomputed_img_feat=precomputed_img_feat,
    )
    gs_all, voxel_stats = raw_model.gaussian_adapter(raw_outputs, prepared.coords, return_stats=True)
    num_frames = prepared.B * prepared.T
    frame_gs = decouple_frame_gs(gs_all, prepared.sem_labels, prepared.batch_idxs, num_frames, raw_model.num_queries)
    _attach_frame_rgb_aux(frame_gs=frame_gs, raw_outputs=raw_outputs)
    static_ids_tensor = torch.tensor(STATIC_SEMANTIC_IDS, dtype=torch.long, device=prepared.device)
    return ForwardOutputs(
        raw_model=raw_model,
        raw_outputs=raw_outputs,
        gs_all=gs_all,
        voxel_stats=voxel_stats,
        frame_gs=frame_gs,
        static_ids_tensor=static_ids_tensor,
    )


def _attach_frame_rgb_aux(
    *,
    frame_gs: list[dict[str, Tensor]],
    raw_outputs: dict[str, Tensor],
) -> None:
    rgb_aux = raw_outputs.get("rgb_aux")
    if not isinstance(rgb_aux, dict):
        return
    decode_batch = rgb_aux.get("decode_batch_idxs")

    aux_specs = (
        ("visible_query_mask", "visible_query_mask"),
        ("prior_confidence", "prior_confidence"),
        ("propagated_support", "propagated_support"),
        ("sampled_rgb_pre_prop", "sampled_rgb_pre_prop"),
        ("sampled_rgb_post_prop", "sampled_rgb_post_prop"),
    )
    aux_tensors = {
        scene_key: rgb_aux.get(aux_key)
        for aux_key, scene_key in aux_specs
        if isinstance(rgb_aux.get(aux_key), Tensor)
    }
    for frame in frame_gs:
        num_queries = int(frame["xyz"].shape[0])
        if num_queries == 0:
            continue
        # Default to zero-observation aux so opacity stabilization remains well-defined
        # even for frames without decoded RGB supervision.
        for scene_key, aux_value in aux_tensors.items():
            frame[scene_key] = aux_value.new_zeros((num_queries, aux_value.shape[-1]))

    if not isinstance(decode_batch, Tensor):
        return

    for fi, frame in enumerate(frame_gs):
        frame_mask = decode_batch == fi
        if not frame_mask.any():
            continue
        for scene_key, aux_value in aux_tensors.items():
            frame[scene_key] = aux_value[frame_mask].reshape(-1, aux_value.shape[-1])


def build_render_view_inputs(
    *,
    prepared: PreparedBatch,
    forward_outputs: ForwardOutputs,
    criterion: Occ2GaussianCriterion | None,
    scene_gs: dict[str, Tensor],
    b_idx: int,
    t_idx: int,
    v_idx: int,
    semantic_dim: int,
    dense_decoder_mode: str,
    split: str,
    rgb_enabled: bool,
    occ_mask_cache: dict[tuple[int, int, int], Tensor],
    pixels_cache: dict[tuple[int, int, str, str], Tensor],
) -> ViewLossInputs:
    raw_model = forward_outputs.raw_model
    raw_outputs = forward_outputs.raw_outputs
    s2e = prepared.sensor2ego[b_idx, t_idx, v_idx]
    w2c = ego2camera_w2c(s2e)
    K_cam = prepared.intrinsics[b_idx, t_idx, v_idx]

    render_out = render_gaussians(
        gs_dict=scene_gs,
        viewmat=w2c,
        K=K_cam,
        image_hw=(prepared.H, prepared.W),
        bg_color=torch.zeros(3, device=prepared.device),
        semantic_dim=semantic_dim,
        enable_rgb=rgb_enabled,
    )
    if raw_model.sky_model is not None:
        from models.sky import render_sky_from_template

        frame_idx = b_idx * prepared.T + t_idx
        sky_template_all = raw_outputs.get("sky_template")
        if isinstance(sky_template_all, dict):
            sky_template = {}
            for key, value in sky_template_all.items():
                if isinstance(value, Tensor) and value.shape[0] > frame_idx:
                    sky_template[key] = value[frame_idx]
        else:
            sky_template = {}

        if sky_template:
            sky_render = render_sky_from_template(
                sky_template=sky_template,
                camera_center=s2e[:3, 3],
                target_viewmat=w2c,
                target_intrinsics=K_cam,
                image_hw=(prepared.H, prepared.W),
            )
        else:
            sky_render = {
                "sky_rgb_raw": torch.zeros((3, prepared.H, prepared.W), device=prepared.device, dtype=K_cam.dtype),
                "sky_alpha": torch.zeros((1, prepared.H, prepared.W), device=prepared.device, dtype=K_cam.dtype),
            }
        scene_alpha = render_out.get("alpha_shared")
        if scene_alpha is None:
            scene_alpha = torch.zeros_like(sky_render["sky_alpha"])
        scene_rgb = render_out.get("rgb")
        if scene_rgb is None:
            scene_rgb = torch.zeros_like(sky_render["sky_rgb_raw"])
        # DGGT-style composition: the scene render stays the foreground contribution,
        # while the sky branch fills the background through (1 - scene_alpha).
        sky_rgb_raw = sky_render["sky_rgb_raw"]
        sky_rgb = (1.0 - scene_alpha).clamp(0.0, 1.0) * sky_rgb_raw

        render_out["scene_rgb"] = scene_rgb
        render_out["scene_alpha"] = scene_alpha
        render_out["sky_rgb_raw"] = sky_rgb_raw
        render_out["sky_rgb"] = sky_rgb
        render_out["sky_alpha"] = sky_render["sky_alpha"]
        render_out["rgb"] = scene_rgb + sky_rgb

    gt_img = prepared.gt_images[b_idx, t_idx, v_idx]
    pred_view: dict[str, Any] = {
        "semantic": render_out["semantic"].unsqueeze(0),
        "depth": render_out["depth"].unsqueeze(0),
        "render_normal": render_out["render_normal"].unsqueeze(0),
    }

    dense_enabled = torch.tensor(0.0, device=prepared.device)
    dense_vs_render_l1 = torch.tensor(0.0, device=prepared.device)
    pred_rgb_view: Tensor | None = None
    dense_pred_rgb: Tensor | None = None
    if "rgb" in render_out and rgb_enabled:
        pred_rgb_view = render_out["rgb"].unsqueeze(0)
        if _use_dense_rgb_decoder(raw_model, dense_decoder_mode, split=split):
            dense_pred_rgb = _predict_dense_rgb_view(
                raw_model=raw_model,
                raw_outputs=raw_outputs,
                render_out=render_out,
                b_idx=b_idx,
                v_idx=v_idx,
            )
            if dense_pred_rgb is not None:
                dense_enabled = torch.tensor(1.0, device=prepared.device)
                dense_vs_render_l1 = torch.abs(
                    dense_pred_rgb - pred_rgb_view.detach()
                ).mean()
                pred_rgb_view = dense_pred_rgb
        pred_view["rgb"] = pred_rgb_view
    if "rgb" in scene_gs:
        pred_view["gs_rgb"] = scene_gs["rgb"]
    if "opacity" in scene_gs:
        pred_view["opacity"] = scene_gs["opacity"]
    if "scene_rgb" in render_out:
        pred_view["scene_rgb"] = render_out["scene_rgb"].unsqueeze(0)
    if "scene_alpha" in render_out:
        pred_view["scene_alpha"] = render_out["scene_alpha"].unsqueeze(0)
    if "sky_rgb" in render_out:
        pred_view["sky_rgb"] = render_out["sky_rgb"].unsqueeze(0)
    if "sky_alpha" in render_out:
        pred_view["sky_alpha"] = render_out["sky_alpha"].unsqueeze(0)

    batch_view: dict[str, Any] = {"gt_rgb": gt_img.unsqueeze(0)}

    rgb_supervision_mask, anchor_rgb_mask, mask_logs = _build_rgb_supervision_masks(
        batch=prepared.raw_batch,
        b_idx=b_idx,
        t_idx=t_idx,
        v_idx=v_idx,
        sensor2ego=s2e,
        intrinsics=K_cam,
        image_hw=(prepared.H, prepared.W),
        criterion=criterion,
        device=prepared.device,
        occ_mask_cache=occ_mask_cache,
        pixels_cache=pixels_cache,
    )
    batch_view["rgb_supervision_mask"] = rgb_supervision_mask
    batch_view["anchor_rgb_mask"] = anchor_rgb_mask

    raw_batch = prepared.raw_batch
    if "lidar_depth" in raw_batch:
        batch_view["lidar_depth"] = raw_batch["lidar_depth"][b_idx, t_idx, v_idx].unsqueeze(0).to(prepared.device)
    if "sem_mask_2d" in raw_batch:
        batch_view["gt_semantic"] = raw_batch["sem_mask_2d"][b_idx, t_idx, v_idx].unsqueeze(0).to(prepared.device).long()
    if "dynamic_mask" in raw_batch:
        batch_view["dynamic_mask"] = raw_batch["dynamic_mask"][b_idx, t_idx, v_idx].unsqueeze(0).to(prepared.device)
    if "sky_mask" in raw_batch:
        batch_view["sky_mask"] = raw_batch["sky_mask"][b_idx, t_idx, v_idx].unsqueeze(0).unsqueeze(0).to(prepared.device)
    if "dense_normal" in raw_batch:
        batch_view["dense_normal"] = raw_batch["dense_normal"][b_idx, t_idx, v_idx].unsqueeze(0).to(prepared.device)
    batch_view["intrinsics"] = K_cam.unsqueeze(0)

    geom_visible_mask = render_out.get("alpha_shared", render_out["depth"]).unsqueeze(0)
    if "query_keep" in scene_gs:
        struct_active_mask = (scene_gs["query_keep"] > 0.5).float()
    elif "importance" in scene_gs:
        struct_active_mask = (scene_gs["importance"] > 0.0).float()
    else:
        struct_active_mask = torch.ones_like(scene_gs["xyz"][:, :1])
    visible_query_mask = scene_gs.get("visible_query_mask")
    if visible_query_mask is None:
        visible_query_mask = struct_active_mask.new_zeros(struct_active_mask.shape)
    batch_view["visible_query_mask"] = visible_query_mask
    batch_view["struct_active_mask"] = struct_active_mask

    mask_logs = dict(mask_logs)
    mask_logs["mask/geom_visible_ratio"] = geom_visible_mask.mean().detach()
    mask_logs["mask/struct_active_ratio"] = struct_active_mask.mean().detach()
    mask_logs["mask/visible_query_ratio"] = visible_query_mask.float().mean().detach()
    if "sky_mask" in batch_view:
        mask_logs["mask/sky_ratio"] = batch_view["sky_mask"].float().mean().detach()
    mask_dict = {
        "rgb_supervision_mask": rgb_supervision_mask,
        "anchor_rgb_mask": anchor_rgb_mask,
        "geom_visible_mask": geom_visible_mask,
        "struct_active_mask": struct_active_mask,
    }
    mask_dict["visible_query_mask"] = visible_query_mask
    batch_view.update(mask_dict)

    return ViewLossInputs(
        w2c=w2c,
        K_cam=K_cam,
        pred_view=pred_view,
        batch_view=batch_view,
        mask_dict=mask_dict,
        mask_logs=mask_logs,
        render_out=render_out,
        gt_rgb=gt_img,
        pred_rgb=pred_rgb_view.squeeze(0) if pred_rgb_view is not None else None,
        dense_pred_rgb=dense_pred_rgb.squeeze(0) if dense_pred_rgb is not None else None,
        dense_enabled=dense_enabled,
        dense_vs_render_l1=dense_vs_render_l1.detach(),
    )


def compute_temporal_bundle(
    criterion: Occ2GaussianCriterion,
    raw_items: dict[str, Tensor],
    diagnostics: dict[str, Tensor] | None = None,
) -> LossBundle:
    if not raw_items:
        reference = next(iter(diagnostics.values())) if diagnostics else torch.tensor(0.0)
        return LossBundle.empty(reference, name="temporal")
    return criterion.compute_temporal_losses(raw_items, diagnostics)


def accumulate_bundle_logs(
    log_sums: dict[str, Tensor],
    *,
    bundle: LossBundle | None = None,
    extra_logs: dict[str, Tensor] | None = None,
) -> None:
    if bundle is not None:
        extra_logs = {**bundle.to_log_dict(), **(extra_logs or {})}
    if extra_logs is None:
        return
    for key, value in extra_logs.items():
        if isinstance(value, Tensor) and value.numel() == 1:
            log_sums[key] = log_sums.get(key, torch.zeros_like(value)) + value.detach()


def _safe_tensor_mean(tensor: Tensor, mask: Tensor | None = None) -> Tensor:
    """Mean that returns 0 for empty selections."""
    if mask is not None:
        tensor = tensor[mask]
    if tensor.numel() == 0:
        device = mask.device if mask is not None else tensor.device
        return torch.tensor(0.0, device=device)
    return tensor.float().mean()


def _tensor_stats_line(prefix: str, tensor: Tensor) -> str:
    data = tensor.detach().float()
    if data.numel() == 0:
        return f"{prefix}: empty"
    return (
        f"{prefix}: min={float(data.min().item()):.4f} "
        f"mean={float(data.mean().item()):.4f} "
        f"max={float(data.max().item()):.4f} | "
        f"p01={float(torch.quantile(data, 0.01).item()):.4f} "
        f"p99={float(torch.quantile(data, 0.99).item()):.4f}"
    )


def _count_query_keep(query_keep: Tensor | None) -> tuple[Tensor | None, Tensor | None]:
    """Return actual kept-gaussian count and ratio from query_keep."""
    if query_keep is None:
        return None, None
    keep_mask = query_keep > 0.5
    keep_count = keep_mask.float().sum().detach()
    keep_ratio = keep_mask.float().mean().detach()
    return keep_count, keep_ratio


def _frame_budget_keep_count(frame_gs: dict[str, Tensor]) -> int:
    """Count budget-kept gaussians for one frame_gs dict."""
    query_keep = frame_gs.get("query_keep")
    if query_keep is None or query_keep.numel() == 0:
        return int(frame_gs["xyz"].shape[0]) if "xyz" in frame_gs else 0
    keep = query_keep > 0.5
    return int(keep.sum().item())


def train_step(
    model: nn.Module,
    criterion: Occ2GaussianCriterion,
    batch: dict[str, Any],
    device: torch.device,
    num_views_per_iter: int,
    semantic_dim: int,
    grad_accum_steps: int = 1,
    temporal_dynamic_max_points: int = 1024,
    render_max_distance: float = 90.0,
    render_max_gaussians: int = 1200000,
    struct_weight: float = 1.0,
    render_weight: float = 1.0,
    temporal_weight: float = 0.0,
    sem_noise_rate: float = 0.0,
    num_sem_classes: int = 20,
    global_step: int = 0,
    dyn_aux_every_n: int = 5,
    dense_decoder_mode: str = "train_val",
    epoch: int = 0,
    train_render_use_budget_mask: bool = False,
    train_render_budget_warmup_epochs: int = 0,
    temporal_decay_enabled: bool = True,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Forward + per-view rendering + loss for one batch."""
    prepared = prepare_train_batch(batch, device)
    raw_batch = prepared.raw_batch
    B = prepared.B
    T = prepared.T
    temporal_dynamic_ratio = float(criterion.config.temporal_dynamic_ratio)
    temporal_dyn_aux_ratio = float(criterion.config.temporal_dyn_aux_ratio)
    temporal_warp_ratio = float(criterion.config.temporal_warp_ratio)
    temporal_scene_flow_ratio = float(criterion.config.temporal_scene_flow_ratio)
    temporal_lifespan_ratio = float(criterion.config.temporal_lifespan_ratio)

    if T > 1 and temporal_dynamic_ratio > 0 and prepared.ego2global is None:
        raise KeyError(
            "Missing 'ego2global_mat' for temporal dynamic loss in multi-frame training."
        )

    raw_model = model.module if isinstance(model, DDP) else model

    if sem_noise_rate > 0 and model.training:
        sem_input = _apply_semantic_dropout(
            prepared.sem_labels,
            prepared.batch_idxs,
            prepared.coords,
            sem_noise_rate,
            num_sem_classes,
            raw_model.gaussian_adapter.voxel_size,
            raw_model.gaussian_adapter.origin,
        )
    else:
        sem_input = prepared.sem_labels

    forward_outputs = prepare_forward_outputs(
        model,
        prepared,
        sem_input=sem_input,
    )
    raw_model = forward_outputs.raw_model
    raw_outputs = forward_outputs.raw_outputs
    gs_all = forward_outputs.gs_all
    voxel_stats = forward_outputs.voxel_stats

    total_loss = torch.tensor(0.0, device=device)
    log_dict: dict[str, Tensor] = {}

    pred_3d: dict[str, Any] = {
        "voxel_feat": raw_outputs["sem"],
        "voxel_prob": voxel_stats["voxel_prob"],
        "voxel_sem": voxel_stats["voxel_sem"],
        "query_occ": voxel_stats.get("query_occ"),
        "opacity": voxel_stats.get("opacity"),
        "query_keep": voxel_stats.get("query_keep"),
        "soft_count_keep": voxel_stats.get("soft_count_keep"),
        "soft_count_floor": voxel_stats.get("soft_count_floor"),
        "importance": voxel_stats.get("importance"),
        "scales": gs_all["scale"],
        "flat_up_alignment": gs_all.get("flat_up_alignment"),
        "flat_vertical_extent": gs_all.get("flat_vertical_extent"),
        "voxel_types": raw_batch["voxel_types"].to(device),
    }
    if "decode_coords" in raw_outputs:
        log_dict["rgb/num_decode_voxels"] = torch.tensor(
            float(raw_outputs["decode_coords"].shape[0]), device=device,
        )
    log_dict["rgb/num_queries"] = torch.tensor(float(raw_model.num_queries), device=device)
    generated_gaussian_count = torch.tensor(float(gs_all["xyz"].shape[0]), device=device)
    log_dict["struct/generated_gaussian_count"] = generated_gaussian_count
    decode_voxel_count = raw_outputs.get("decode_coords")
    if isinstance(decode_voxel_count, Tensor) and decode_voxel_count.shape[0] > 0:
        log_dict["struct/generated_gaussian_per_voxel"] = generated_gaussian_count / float(
            decode_voxel_count.shape[0],
        )
    query_keep_stats = voxel_stats.get("query_keep")
    keep_count, keep_ratio_actual = _count_query_keep(query_keep_stats)
    if keep_count is not None and keep_ratio_actual is not None:
        log_dict["struct/budget_keep_gaussian_count"] = keep_count
        log_dict["struct/budget_keep_ratio_actual"] = keep_ratio_actual

    rgb_aux = raw_outputs.get("rgb_aux")
    rgb_aux_summary = rgb_aux.get("summary") if isinstance(rgb_aux, dict) else None
    for summary_key, log_key in (
        ("color_chunk_n", "rgb/color_chunk_n"),
        ("path_mode", "rgb/path_mode"),
        ("projected_chunk_voxels", "rgb/projected_chunk_voxels"),
        ("projected_chunk_queries", "rgb/projected_chunk_queries"),
        ("projected_chunk_feat_dim", "rgb/projected_chunk_feat_dim"),
        ("obs_vis_ratio", "rgb/obs_vis_ratio"),
        ("prior_conf_mean", "rgb/prior_conf_mean"),
        ("prior_conf_visible_mean", "rgb/prior_conf_visible_mean"),
        ("prior_conf_invisible_mean", "rgb/prior_conf_invisible_mean"),
        ("propagated_support_ratio", "rgb/propagated_support_ratio"),
        ("sampled_rgb_pre_prop_mean", "rgb/sampled_rgb_pre_prop_mean"),
        ("sampled_rgb_post_prop_mean", "rgb/sampled_rgb_post_prop_mean"),
        ("prior_mix_mean", "rgb/prior_mix_mean"),
        ("free_rgb_ratio", "rgb/free_rgb_ratio"),
        ("cuda_allocated_before_color_mb", "rgb/cuda_allocated_before_color_mb"),
        ("cuda_allocated_after_color_mb", "rgb/cuda_allocated_after_color_mb"),
    ):
        value = rgb_aux_summary.get(summary_key) if isinstance(rgb_aux_summary, dict) else None
        if isinstance(value, Tensor) and value.numel() == 1:
            log_dict[log_key] = value.detach()
    keep_ratio = voxel_stats.get("keep_ratio")
    if keep_ratio is not None:
        log_dict["struct/keep_ratio_mean"] = keep_ratio.mean().detach()
    soft_count_keep = voxel_stats.get("soft_count_keep")
    if soft_count_keep is not None:
        log_dict["struct/soft_active_count_mean"] = soft_count_keep.mean().detach()
    soft_count_floor = voxel_stats.get("soft_count_floor")
    if soft_count_floor is not None:
        log_dict["struct/keep_floor_mean"] = soft_count_floor.mean().detach()
    importance_stats = voxel_stats.get("importance")
    if importance_stats is not None:
        log_dict["struct/importance_mean"] = importance_stats.mean().detach()
    opacity_stats = voxel_stats.get("opacity")
    if opacity_stats is not None:
        log_dict["render/query_opacity_mean"] = opacity_stats.mean().detach()
    if query_keep_stats is not None:
        hard_keep = query_keep_stats.float()
        log_dict["struct/hard_keep_count_mean"] = hard_keep.sum(dim=1).mean().detach()
    # Scale diagnostics: detect "fewer, larger" drift
    _scales = gs_all["scale"].detach()
    _scale_mean_per_gs = _scales.mean(dim=-1)
    log_dict["struct/scale_mean"] = _scale_mean_per_gs.mean()
    log_dict["struct/scale_max"] = _scale_mean_per_gs.max()
    log_dict["struct/scale_p90"] = torch.quantile(_scale_mean_per_gs.float(), 0.9)
    if "decode_sem_ids" in raw_outputs:
        _ground_ids = raw_model.gaussian_adapter._GROUND_IDS
        _sem_flat = raw_outputs["decode_sem_ids"].long().repeat_interleave(raw_model.num_queries)
        _gnd_mask = torch.zeros_like(_sem_flat, dtype=torch.bool)
        for _gid in _ground_ids:
            _gnd_mask |= _sem_flat == _gid
        if _gnd_mask.any():
            log_dict["struct/ground_z_scale_mean"] = _scales[_gnd_mask, 2].mean()
    batch_3d: dict[str, Any] = {
        "voxel_label": prepared.sem_labels,
        "epoch": torch.tensor(epoch, device=device, dtype=torch.long),
    }
    struct_bundle = criterion.compute_struct_losses(pred_3d, batch_3d)
    log_3d = struct_bundle.to_log_dict()
    weighted_loss_3d = struct_weight * struct_bundle.total
    total_loss = total_loss + weighted_loss_3d / grad_accum_steps
    log_dict.update(log_3d)
    if "struct/quota/effective_count_mean" in log_3d:
        log_dict["struct/effective_count_mean"] = log_3d["struct/quota/effective_count_mean"]
    if "struct/quota/soft_count_floor_mean" in log_3d:
        log_dict["struct/keep_floor_mean"] = log_3d["struct/quota/soft_count_floor_mean"]
    if "struct/quota/soft_count_keep_mean" in log_3d:
        log_dict["struct/soft_active_count_mean"] = log_3d["struct/quota/soft_count_keep_mean"]
    log_dict["loss/struct_total"] = weighted_loss_3d.detach()

    frame_gs = forward_outputs.frame_gs
    static_ids_tensor = forward_outputs.static_ids_tensor

    temporal_raw_items: dict[str, Tensor] = {}
    temporal_diag: dict[str, Tensor] = {}
    if temporal_dynamic_ratio > 0 and T > 1 and temporal_weight > 0:
        temporal_raw_items["dynamic"] = _dynamic_temporal_consistency_loss(
            frame_gs=frame_gs,
            B=B,
            T=T,
            static_ids_tensor=static_ids_tensor,
            ego2global=prepared.ego2global,
            max_points=temporal_dynamic_max_points,
        )

    timestamps: Tensor | None = None
    if T > 1:
        timestamps = raw_batch.get("timestamps_dggt")
        if timestamps is None:
            raise KeyError("Missing 'timestamps_dggt' for multi-frame training.")
        timestamps = timestamps.to(device=device, dtype=torch.float32)

    sampled_views = random.sample(list(range(prepared.V)), min(num_views_per_iter, prepared.V))
    use_budget_mask_now = bool(
        train_render_use_budget_mask and epoch >= max(int(train_render_budget_warmup_epochs), 0)
    )
    occ_mask_cache: dict[tuple[int, int, int], Tensor] = {}

    n_render_calls = 0
    n_render_total = len(sampled_views) * (B * T) * grad_accum_steps
    view_log_sums: dict[str, Tensor] = {}
    temporal_view_sums: dict[str, Tensor] = {}
    render_bundle_total_sum = torch.tensor(0.0, device=device)
    rendered_scene_counts: list[int] = []

    for b_idx in range(B):
        for t_idx in range(T):
            target_ego2global_inv = None
            if prepared.ego2global is not None and T > 1:
                target_ego2global_inv = torch.inverse(prepared.ego2global[b_idx, t_idx])

            scene_gs = assemble_scene_for_render(
                frame_gs=frame_gs,
                target_t_idx=t_idx,
                T=T,
                b_idx=b_idx,
                static_ids_tensor=static_ids_tensor,
                timestamps=(timestamps[b_idx] if timestamps is not None else None),
                ego2global=prepared.ego2global,
                target_ego2global_inv=target_ego2global_inv,
                render_max_distance=render_max_distance,
                render_max_gaussians=render_max_gaussians,
                use_budget_mask=use_budget_mask_now,
                temporal_decay_enabled=temporal_decay_enabled,
            )
            if scene_gs.get("xyz") is None or scene_gs["xyz"].shape[0] == 0:
                raise RuntimeError(
                    f"Empty scene_gs at b={b_idx}, t={t_idx}. Check gaussian generation and culling settings."
                )
            rendered_scene_counts.append(int(scene_gs["xyz"].shape[0]))

            for v_idx in sampled_views:
                view_inputs = build_render_view_inputs(
                    prepared=prepared,
                    forward_outputs=forward_outputs,
                    criterion=criterion,
                    scene_gs=scene_gs,
                    b_idx=b_idx,
                    t_idx=t_idx,
                    v_idx=v_idx,
                    semantic_dim=semantic_dim,
                    dense_decoder_mode=dense_decoder_mode,
                    split="train",
                    rgb_enabled=_rgb_stage_enabled(epoch, int(criterion.config.rgb_pass_start_epoch)),
                    occ_mask_cache=occ_mask_cache,
                    pixels_cache=_PIXEL_GRID_CACHE,
                )

                if prepared.V > 1 and temporal_warp_ratio > 0 and temporal_weight > 0:
                    tgt_v_idx = (v_idx + 1) % prepared.V
                    tgt_s2e = prepared.sensor2ego[b_idx, t_idx, tgt_v_idx]
                    tgt_K = prepared.intrinsics[b_idx, t_idx, tgt_v_idx]
                    src_s2e = prepared.sensor2ego[b_idx, t_idx, v_idx]
                    T_src2tgt = torch.inverse(tgt_s2e) @ src_s2e

                    inv_K_src = torch.eye(4, device=device, dtype=view_inputs.K_cam.dtype)
                    inv_K_src[:3, :3] = torch.inverse(view_inputs.K_cam)
                    K_tgt_4x4 = torch.eye(4, device=device, dtype=tgt_K.dtype)
                    K_tgt_4x4[:3, :3] = tgt_K

                    view_inputs.batch_view["warp_src_rgb"] = view_inputs.gt_rgb.unsqueeze(0)
                    view_inputs.batch_view["warp_tgt_rgb"] = prepared.gt_images[b_idx, t_idx, tgt_v_idx].unsqueeze(0)
                    view_inputs.batch_view["warp_inv_K_src"] = inv_K_src.unsqueeze(0)
                    view_inputs.batch_view["warp_K_tgt"] = K_tgt_4x4.unsqueeze(0)
                    view_inputs.batch_view["warp_T_src2tgt"] = T_src2tgt.unsqueeze(0)

                render_bundle = criterion.compute_render_losses(
                    view_inputs.pred_view,
                    view_inputs.batch_view,
                )
                weighted_render = render_weight * render_bundle.total
                total_loss = total_loss + weighted_render / n_render_total
                n_render_calls += 1
                render_bundle_total_sum = render_bundle_total_sum + render_bundle.total.detach()

                accumulate_bundle_logs(view_log_sums, bundle=render_bundle)
                accumulate_bundle_logs(view_log_sums, extra_logs=view_inputs.mask_logs)
                view_log_sums["rgb/dense_enabled"] = view_log_sums.get(
                    "rgb/dense_enabled", torch.zeros(1, device=device)
                ) + view_inputs.dense_enabled
                view_log_sums["rgb/dense_vs_render_l1"] = view_log_sums.get(
                    "rgb/dense_vs_render_l1", torch.zeros(1, device=device)
                ) + view_inputs.dense_vs_render_l1

                if prepared.V > 1 and temporal_warp_ratio > 0 and temporal_weight > 0:
                    loss_warp = criterion.warp_loss(
                        render_depth=view_inputs.pred_view["depth"],
                        src_rgb=view_inputs.batch_view["warp_src_rgb"],
                        tgt_rgb=view_inputs.batch_view["warp_tgt_rgb"],
                        inv_K_src=view_inputs.batch_view["warp_inv_K_src"],
                        K_tgt=view_inputs.batch_view["warp_K_tgt"],
                        T_src2tgt=view_inputs.batch_view["warp_T_src2tgt"],
                    )
                    temporal_view_sums["warp"] = temporal_view_sums.get(
                        "warp", torch.zeros(1, device=device)
                    ) + loss_warp.detach()

                _run_dyn_aux = (
                    temporal_dyn_aux_ratio > 0
                    and "sem_mask_2d" in raw_batch
                    and "dynamic_mask" in raw_batch
                    and (dyn_aux_every_n <= 1 or global_step % dyn_aux_every_n == 0)
                    and temporal_weight > 0
                )
                if _run_dyn_aux:
                    dyn_gs = extract_dynamic_only_gs(scene_gs, frame_gs, t_idx, b_idx, T, static_ids_tensor)
                    n_dyn = dyn_gs["xyz"].shape[0] if "xyz" in dyn_gs else 0
                    if n_dyn > 0:
                        dyn_render = render_gaussians(
                            gs_dict=dyn_gs,
                            viewmat=view_inputs.w2c,
                            K=view_inputs.K_cam,
                            image_hw=(prepared.H, prepared.W),
                            bg_color=torch.zeros(3, device=device),
                            semantic_dim=semantic_dim,
                            enable_rgb=False,
                        )
                        dyn_sem_pred = dyn_render["semantic"]
                        gt_sem_2d = raw_batch["sem_mask_2d"][b_idx, t_idx, v_idx].to(device).long()
                        dyn_mask_2d = raw_batch["dynamic_mask"][b_idx, t_idx, v_idx].to(device)
                        dyn_valid = dyn_mask_2d > 0.5
                        if dyn_valid.any():
                            dyn_logits = dyn_sem_pred[:, dyn_valid].T
                            dyn_gt = gt_sem_2d[dyn_valid]
                            loss_dyn_aux_sem = F.cross_entropy(
                                dyn_logits,
                                dyn_gt.clamp(0, semantic_dim - 1),
                                ignore_index=0,
                            )
                            view_log_sums["dyn_aux/loss_sem"] = view_log_sums.get(
                                "dyn_aux/loss_sem", torch.zeros(1, device=device)
                            ) + loss_dyn_aux_sem.detach()
                            temporal_view_sums["dyn_aux"] = temporal_view_sums.get(
                                "dyn_aux", torch.zeros(1, device=device)
                            ) + loss_dyn_aux_sem.detach()
                    view_log_sums["dyn_aux/n_gaussians"] = view_log_sums.get(
                        "dyn_aux/n_gaussians", torch.zeros(1, device=device)
                    ) + torch.tensor(float(n_dyn), device=device)

    if n_render_calls > 0:
        if temporal_warp_ratio > 0 and temporal_weight > 0:
            temporal_raw_items["warp"] = temporal_view_sums.get("warp", torch.zeros(1, device=device)) / n_render_calls
        if temporal_dyn_aux_ratio > 0 and temporal_weight > 0:
            temporal_raw_items["dyn_aux"] = temporal_view_sums.get("dyn_aux", torch.zeros(1, device=device)) / n_render_calls
            if "dyn_aux/n_gaussians" in view_log_sums:
                temporal_diag["dyn_aux/n_gaussians"] = view_log_sums["dyn_aux/n_gaussians"] / n_render_calls

    if temporal_scene_flow_ratio > 0 and T > 1 and temporal_weight > 0:
        temporal_raw_items["scene_flow"] = _scene_flow_regularization(
            frame_gs=frame_gs,
            B=B,
            T=T,
            static_ids_tensor=static_ids_tensor,
            ego2global=prepared.ego2global,
        )

    if T > 1 and "gamma" in gs_all and temporal_lifespan_ratio > 0 and temporal_weight > 0:
        temporal_raw_items["lifespan"] = compute_lifespan_loss(gs_all["gamma"])

    temporal_bundle = (
        compute_temporal_bundle(criterion, temporal_raw_items, temporal_diag)
        if temporal_raw_items or temporal_diag
        else LossBundle.empty(total_loss, name="temporal")
    )
    weighted_temporal = temporal_weight * temporal_bundle.total
    total_loss = total_loss + weighted_temporal / grad_accum_steps

    if n_render_calls > 0:
        for k, v in view_log_sums.items():
            log_dict[k] = v / n_render_calls
    if rendered_scene_counts:
        rendered_counts = torch.tensor(rendered_scene_counts, device=device, dtype=torch.float32)
        log_dict["render/rendered_gaussian_count_mean"] = rendered_counts.mean()
        log_dict["render/rendered_gaussian_count_max"] = rendered_counts.max()
    log_dict.update(temporal_bundle.to_log_dict())
    log_dict["n_render_calls"] = torch.tensor(float(n_render_calls), device=device)
    render_raw_avg = render_bundle_total_sum / max(n_render_calls, 1)
    weighted_render_total = render_weight * render_raw_avg
    log_dict["loss/render_total"] = weighted_render_total.detach()
    log_dict["loss/temporal_total"] = weighted_temporal.detach()
    log_dict["loss/total"] = weighted_render_total.detach() + weighted_temporal.detach() + weighted_loss_3d.detach()

    detached_log_dict: dict[str, Tensor | float | int] = {}
    for k, v in log_dict.items():
        detached_log_dict[k] = v.detach() if isinstance(v, Tensor) else v
    return total_loss, detached_log_dict


@torch.inference_mode()
def validate_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    num_views: int,
    semantic_dim: int,
    max_batches: int = 0,
    epoch: int = 0,
    exporter: ValidationResultExporter | None = None,
    export_ply: bool = True,
    ply_color_mode: str = "auto",
    render_max_distance: float = 90.0,
    render_max_gaussians: int = 1200000,
    dense_decoder_mode: str = "train_val",
    use_budget_mask: bool = True,
    collect_budgeted_diagnostics: bool = False,
    temporal_decay_enabled: bool = True,
    rgb_pass_start_epoch: int = 0,
) -> dict[str, float]:
    """验证阶段统一指标评估。"""
    model.eval()
    raw_model = model.module if isinstance(model, DDP) else model
    metrics = ValidationMetrics(num_classes=semantic_dim, ignore_index=0)
    generated_gauss_counts: list[int] = []
    budget_keep_gauss_counts: list[int] = []
    gauss_counts: list[int] = []
    budgeted_gauss_counts: list[int] = []
    dyn_gauss_counts: list[int] = []
    per_t_stats: dict[int, dict[str, list[float]]] = {}

    exported_anchor = False
    occ_mask_cache: dict[tuple[int, int, int], Tensor] = {}
    for batch_idx, batch in enumerate(dataloader):
        if max_batches > 0 and batch_idx >= max_batches:
            break

        prepared = prepare_val_batch(batch, device)
        B = prepared.B
        T = prepared.T
        V = prepared.V
        if exporter is not None and batch_idx == exporter.anchor_batch:
            if exporter.anchor_b >= B or exporter.anchor_t >= T or exporter.anchor_view >= V:
                raise ValueError(
                    "Invalid visualization anchor index: "
                    f"(batch={exporter.anchor_batch}, b={exporter.anchor_b}, "
                    f"t={exporter.anchor_t}, v={exporter.anchor_view}) with "
                    f"current shape B={B}, T={T}, V={V}"
                )

        forward_outputs = prepare_forward_outputs(
            model,
            prepared,
            sem_input=prepared.sem_labels,
        )
        raw_model = forward_outputs.raw_model
        raw_outputs = forward_outputs.raw_outputs
        gs_all = forward_outputs.gs_all
        metrics.update_3d_semantic(raw_outputs["sem"], prepared.sem_labels)

        frame_gs = forward_outputs.frame_gs
        for frame in frame_gs:
            generated_gauss_counts.append(int(frame["xyz"].shape[0]))
            budget_keep_gauss_counts.append(_frame_budget_keep_count(frame))

        timestamps: Tensor | None = None
        if T > 1:
            timestamps = batch.get("timestamps_dggt")
            if timestamps is None:
                raise KeyError("Missing 'timestamps_dggt' for multi-frame validation.")
            timestamps = timestamps.to(device=device, dtype=torch.float32)

        static_ids_tensor = forward_outputs.static_ids_tensor
        eval_views = list(range(min(num_views, V)))

        for b_idx in range(B):
            for t_idx in range(T):
                target_ego2global_inv = None
                if prepared.ego2global is not None and T > 1:
                    target_ego2global_inv = torch.inverse(prepared.ego2global[b_idx, t_idx])

                scene_gs = assemble_scene_for_render(
                    frame_gs=frame_gs,
                    target_t_idx=t_idx,
                    T=T,
                    b_idx=b_idx,
                    static_ids_tensor=static_ids_tensor,
                    timestamps=(timestamps[b_idx] if timestamps is not None else None),
                    ego2global=prepared.ego2global,
                    target_ego2global_inv=target_ego2global_inv,
                    render_max_distance=render_max_distance,
                    render_max_gaussians=render_max_gaussians,
                    use_budget_mask=use_budget_mask,
                    temporal_decay_enabled=temporal_decay_enabled,
                )
                if scene_gs.get("xyz") is None or scene_gs["xyz"].shape[0] == 0:
                    raise RuntimeError(
                        f"Empty scene_gs in validation at b={b_idx}, t={t_idx}. "
                        "Check gaussian generation and culling settings."
                    )
                gauss_counts.append(int(scene_gs["xyz"].shape[0]))
                if collect_budgeted_diagnostics and not use_budget_mask:
                    budgeted_scene_gs = assemble_scene_for_render(
                        frame_gs=frame_gs,
                        target_t_idx=t_idx,
                        T=T,
                        b_idx=b_idx,
                        static_ids_tensor=static_ids_tensor,
                        timestamps=(timestamps[b_idx] if timestamps is not None else None),
                        ego2global=prepared.ego2global,
                        target_ego2global_inv=target_ego2global_inv,
                        render_max_distance=render_max_distance,
                        render_max_gaussians=render_max_gaussians,
                        use_budget_mask=True,
                        temporal_decay_enabled=temporal_decay_enabled,
                    )
                    budgeted_gauss_counts.append(int(budgeted_scene_gs["xyz"].shape[0]))

                fi_count = b_idx * T + t_idx
                gs_fi = frame_gs[fi_count]
                if gs_fi["xyz"].shape[0] > 0:
                    n_dyn_count = int((~is_static_semantic(gs_fi["_sem_ids"], static_ids_tensor)).sum().item())
                    dyn_gauss_counts.append(n_dyn_count)

                frame_obs_vis = gs_fi.get("visible_query_mask")
                frame_prior_conf = gs_fi.get("prior_confidence")
                frame_prop_support = gs_fi.get("propagated_support")
                frame_sampled_pre = gs_fi.get("sampled_rgb_pre_prop")
                frame_sampled_post = gs_fi.get("sampled_rgb_post_prop")
                if (
                    isinstance(frame_obs_vis, Tensor)
                    and isinstance(frame_prior_conf, Tensor)
                    and isinstance(frame_prop_support, Tensor)
                ):
                    stats_t = per_t_stats.setdefault(
                        t_idx,
                        {
                            "obs_vis_ratio": [],
                            "propagated_support_ratio": [],
                            "prior_conf_mean": [],
                            "gs_rgb_mean": [],
                            "pred_rgb_mean": [],
                        },
                    )
                    stats_t["obs_vis_ratio"].append(float(frame_obs_vis.float().mean().item()))
                    invisible_frame = frame_obs_vis <= 0.5
                    if invisible_frame.any():
                        stats_t["propagated_support_ratio"].append(
                            float(frame_prop_support[invisible_frame].float().mean().item()),
                        )
                    else:
                        stats_t["propagated_support_ratio"].append(0.0)
                    stats_t["prior_conf_mean"].append(float(frame_prior_conf.float().mean().item()))
                    if "rgb" in scene_gs:
                        stats_t["gs_rgb_mean"].append(float(scene_gs["rgb"].detach().float().mean().item()))

                if export_ply and exporter is not None and batch_idx == exporter.anchor_batch and b_idx == exporter.anchor_b:
                    scene_name = batch["scene_names"][b_idx]
                    token = batch["tokens"][b_idx][t_idx]
                    ply_dir = exporter.vis_root / f"epoch_{epoch:04d}" / "gaussians_3d"
                    if ply_color_mode == "auto":
                            color_mode = "semantic" if not _rgb_stage_enabled(epoch, int(rgb_pass_start_epoch)) else "auto"
                    else:
                        color_mode = ply_color_mode
                    raw_model.gaussian_adapter.export_ply(
                        scene_gs,
                        out_path=ply_dir / f"{scene_name}_{token}_t{t_idx:03d}.ply",
                        sem_dim=semantic_dim,
                        color_mode=color_mode,
                    )

                for v_idx in eval_views:
                    view_inputs = build_render_view_inputs(
                        prepared=prepared,
                        forward_outputs=forward_outputs,
                        criterion=None,
                        scene_gs=scene_gs,
                        b_idx=b_idx,
                        t_idx=t_idx,
                        v_idx=v_idx,
                        semantic_dim=semantic_dim,
                        dense_decoder_mode=dense_decoder_mode,
                        split="val",
                        rgb_enabled=_rgb_stage_enabled(epoch, int(rgb_pass_start_epoch)),
                        occ_mask_cache=occ_mask_cache,
                        pixels_cache=_PIXEL_GRID_CACHE,
                    )
                    render_out = view_inputs.render_out
                    gt_rgb_view = view_inputs.gt_rgb
                    pred_rgb_view = view_inputs.pred_rgb
                    dense_pred_rgb = view_inputs.dense_pred_rgb
                    rgb_supervision_mask = view_inputs.mask_dict["rgb_supervision_mask"]
                    mask_logs = view_inputs.mask_logs
                    if pred_rgb_view is not None and pred_rgb_view.shape[0] == 3:
                        per_t_stats.setdefault(
                            t_idx,
                            {
                                "obs_vis_ratio": [],
                                "propagated_support_ratio": [],
                                "prior_conf_mean": [],
                                "gs_rgb_mean": [],
                                "pred_rgb_mean": [],
                            },
                        )["pred_rgb_mean"].append(float(pred_rgb_view.detach().float().mean().item()))
                        metrics.update_nvs(
                            gt_rgb_view,
                            pred_rgb_view,
                            valid_mask=rgb_supervision_mask.squeeze(0).squeeze(0),
                        )

                    gt_sem = None
                    if "sem_mask_2d" in batch:
                        gt_sem = batch["sem_mask_2d"][b_idx, t_idx, v_idx].unsqueeze(0).to(device).long()
                        metrics.update_2d_semantic(render_out["semantic"].unsqueeze(0), gt_sem)

                    gt_depth = None
                    if "lidar_depth" in batch:
                        gt_depth = batch["lidar_depth"][b_idx, t_idx, v_idx].to(device)
                        valid_depth = gt_depth > 0
                        metrics.update_depth(
                            render_out["depth"].squeeze(0),
                            gt_depth.squeeze(0) if gt_depth.dim() > 2 else gt_depth,
                            valid_depth.squeeze(0) if valid_depth.dim() > 2 else valid_depth,
                        )

                    gt_normal = None
                    if "dense_normal" in batch:
                        gt_normal = batch["dense_normal"][b_idx, t_idx, v_idx].to(device)
                        valid_normal = gt_normal.norm(dim=0) > 0.1
                        metrics.update_normal(render_out["render_normal"], gt_normal, valid_normal)

                    if exporter is not None and not exported_anchor and exporter.should_export(
                        batch_idx=batch_idx, b_idx=b_idx, t_idx=t_idx, v_idx=v_idx
                    ):
                        scene_name = batch["scene_names"][b_idx]
                        token = batch["tokens"][b_idx][t_idx]
                        # ---- RGB/Alpha 诊断（仅锚点打印一次）----
                        if "rgb" in scene_gs:
                            gs_rgb = scene_gs["rgb"].detach()
                            logger.info(_tensor_stats_line("GS RGB stats", gs_rgb))
                            near0 = (gs_rgb < 0.01).float().mean()
                            logger.info("GS RGB near-zero ratio (<0.01): %.2f%%", float(100.0 * near0.item()))
                        if "rgb" in render_out:
                            pr = render_out["rgb"].detach()
                            logger.info(_tensor_stats_line("Pred RGB img stats", pr))
                        if "scene_rgb" in render_out:
                            logger.info(_tensor_stats_line("Scene RGB contrib img stats", render_out["scene_rgb"].detach()))
                        if "sky_rgb" in render_out:
                            logger.info(_tensor_stats_line("Sky RGB contrib img stats", render_out["sky_rgb"].detach()))
                        if dense_pred_rgb is not None:
                            pr_dense = dense_pred_rgb.squeeze(0).detach()
                            logger.info(_tensor_stats_line("Dense RGB img stats", pr_dense))
                        if "alpha_shared" in render_out:
                            logger.info(_tensor_stats_line("Pred AlphaShared img stats", render_out["alpha_shared"].detach()))
                        if "sky_alpha" in render_out:
                            logger.info(_tensor_stats_line("Sky Alpha img stats", render_out["sky_alpha"].detach()))
                        logger.info(
                            "Gaussian counts: generated=%d budget_keep=%d rendered=%d",
                            int(gs_fi["xyz"].shape[0]),
                            _frame_budget_keep_count(gs_fi),
                            int(scene_gs["xyz"].shape[0]),
                        )
                        if frame_sampled_pre is not None:
                            logger.info(_tensor_stats_line("Sampled RGB pre-prop stats", frame_sampled_pre))
                            pre_non_zero = (frame_sampled_pre > 0.0).float().mean()
                            logger.info(
                                "Sampled RGB pre-prop non-zero ratio: %.2f%%",
                                float(100.0 * pre_non_zero.item()),
                            )
                        if frame_sampled_post is not None:
                            logger.info(_tensor_stats_line("Sampled RGB post-prop stats", frame_sampled_post))
                            post_non_zero = (frame_sampled_post > 0.0).float().mean()
                            logger.info(
                                "Sampled RGB post-prop non-zero ratio: %.2f%%",
                                float(100.0 * post_non_zero.item()),
                            )
                        if frame_obs_vis is not None and frame_prior_conf is not None and frame_prop_support is not None:
                            invisible_frame = frame_obs_vis <= 0.5
                            logger.info(
                                "Obs visibility ratio: %.2f%% | Prior confidence mean: %.4f",
                                float(100.0 * frame_obs_vis.float().mean().item()),
                                float(frame_prior_conf.float().mean().item()),
                            )
                            logger.info(
                                "Prior confidence mean on invisible queries: %.4f",
                                float(_safe_tensor_mean(frame_prior_conf, invisible_frame).item()),
                            )
                            logger.info(
                                "Propagated support ratio on invisible queries: %.2f%%",
                                float(100.0 * _safe_tensor_mean(frame_prop_support, invisible_frame).item()),
                            )
                        if "sky_mask" in batch:
                            valid_ratio = float(mask_logs["mask/rgb_valid_ratio"].item())
                            logger.info("RGB supervision ratio: %.2f%%", 100.0 * valid_ratio)

                        anchor_metrics = metrics.compute()
                        gt_normal_for_export = None
                        if gt_normal is not None:
                            gn = gt_normal
                            while gn.dim() > 3:
                                gn = gn.squeeze(0)
                            gt_normal_for_export = gn
                        gt_dynamic_mask = None
                        if "dynamic_mask" in batch:
                            gt_dynamic_mask = batch["dynamic_mask"][b_idx, t_idx, v_idx].to(device)
                        gt_sky_mask = None
                        if "sky_mask" in batch:
                            gt_sky_mask = batch["sky_mask"][b_idx, t_idx, v_idx].to(device)
                        exporter.export(
                            epoch=epoch,
                            scene_name=scene_name,
                            token=token,
                            gt_rgb_chw=prepared.gt_images[b_idx, t_idx, v_idx],
                            pred_depth_chw=render_out["depth"],
                            pred_sem_logits_chw=render_out["semantic"],
                            pred_normal_chw=render_out["render_normal"],
                            gt_depth_hw=gt_depth,
                            gt_sem_hw=(gt_sem.squeeze(0) if gt_sem is not None else None),
                            gt_normal_chw=gt_normal_for_export,
                            alpha_shared_chw=render_out.get("alpha_shared"),
                            extra_metrics=anchor_metrics,
                            pred_rgb_chw=pred_rgb_view,
                            scene_rgb_chw=render_out.get("scene_rgb"),
                            sky_rgb_chw=render_out.get("sky_rgb"),
                            sky_alpha_chw=render_out.get("sky_alpha"),
                            gt_dynamic_mask_hw=gt_dynamic_mask,
                            gt_sky_mask_hw=gt_sky_mask,
                        )
                        exported_anchor = True

                    if exporter is not None and exporter.should_collect_sequence(
                        batch_idx=batch_idx, b_idx=b_idx, v_idx=v_idx
                    ):
                        gt_normal_for_export = None
                        if gt_normal is not None:
                            gn = gt_normal
                            while gn.dim() > 3:
                                gn = gn.squeeze(0)
                            gt_normal_for_export = gn
                        gt_dynamic_mask = None
                        if "dynamic_mask" in batch:
                            gt_dynamic_mask = batch["dynamic_mask"][b_idx, t_idx, v_idx].to(device)
                        gt_sky_mask = None
                        if "sky_mask" in batch:
                            gt_sky_mask = batch["sky_mask"][b_idx, t_idx, v_idx].to(device)
                        exporter.collect_sequence_frame(
                            scene_name=batch["scene_names"][b_idx],
                            t_idx=t_idx,
                            gt_rgb_chw=prepared.gt_images[b_idx, t_idx, v_idx],
                            pred_depth_chw=render_out["depth"],
                            pred_sem_logits_chw=render_out["semantic"],
                            pred_normal_chw=render_out["render_normal"],
                            pred_rgb_chw=pred_rgb_view,
                            gt_depth_hw=gt_depth,
                            gt_sem_hw=(gt_sem.squeeze(0) if gt_sem is not None else None),
                            gt_normal_chw=gt_normal_for_export,
                            alpha_shared_chw=render_out.get("alpha_shared"),
                            scene_rgb_chw=render_out.get("scene_rgb"),
                            sky_rgb_chw=render_out.get("sky_rgb"),
                            sky_alpha_chw=render_out.get("sky_alpha"),
                            gt_dynamic_mask_hw=gt_dynamic_mask,
                            gt_sky_mask_hw=gt_sky_mask,
                        )

    if exporter is not None and not exported_anchor:
        raise RuntimeError(
            "Validation visualization anchor was not exported. "
            "Check --vis_anchor_* and --val_max_batches settings."
        )
    if exporter is not None:
        exporter.flush_sequence(epoch=epoch)

    out = metrics.compute()
    generated_arr = np.asarray(generated_gauss_counts, dtype=np.int64) if generated_gauss_counts else None
    budget_keep_arr = np.asarray(budget_keep_gauss_counts, dtype=np.int64) if budget_keep_gauss_counts else None
    if generated_arr is not None:
        out["val/generated_gaussian_count_mean"] = float(generated_arr.mean())
        out["val/generated_gaussian_count_p95"] = float(np.percentile(generated_arr, 95))
        out["val/generated_gaussian_count_max"] = float(generated_arr.max())
    if budget_keep_arr is not None:
        out["val/budget_keep_gaussian_count_mean"] = float(budget_keep_arr.mean())
        out["val/budget_keep_gaussian_count_p95"] = float(np.percentile(budget_keep_arr, 95))
        out["val/budget_keep_gaussian_count_max"] = float(budget_keep_arr.max())
        if generated_arr is not None:
            out["val/budget_keep_gaussian_ratio"] = float(budget_keep_arr.sum()) / max(
                float(generated_arr.sum()),
                1.0,
            )
    if len(gauss_counts) == 0:
        raise RuntimeError("Validation got no gaussian-count samples.")
    gauss_arr = np.asarray(gauss_counts, dtype=np.int64)
    out["val/gaussian_count_mean"] = float(gauss_arr.mean())
    out["val/gaussian_count_p95"] = float(np.percentile(gauss_arr, 95))
    out["val/gaussian_count_max"] = float(gauss_arr.max())
    if generated_arr is not None:
        logger.info(
            "Gaussian counts: generated(mean=%.0f, max=%d) budget_keep(mean=%.0f, max=%d) rendered(mean=%.0f, max=%d)",
            generated_arr.mean(),
            int(generated_arr.max()),
            budget_keep_arr.mean() if budget_keep_arr is not None else 0.0,
            int(budget_keep_arr.max()) if budget_keep_arr is not None else 0,
            gauss_arr.mean(),
            int(gauss_arr.max()),
        )
    if budgeted_gauss_counts:
        budgeted_arr = np.asarray(budgeted_gauss_counts, dtype=np.int64)
        out["val/budgeted_gaussian_count_mean"] = float(budgeted_arr.mean())
        out["val/budgeted_gaussian_count_p95"] = float(np.percentile(budgeted_arr, 95))
        out["val/budgeted_gaussian_count_max"] = float(budgeted_arr.max())

    if len(dyn_gauss_counts) > 0:
        dyn_arr = np.asarray(dyn_gauss_counts, dtype=np.int64)
        out["val/dyn_gaussian_count_mean"] = float(dyn_arr.mean())
        out["val/dyn_gaussian_ratio"] = float(dyn_arr.sum()) / max(float(gauss_arr.sum()), 1.0)
        logger.info("Dynamic gaussians: mean=%.0f, ratio=%.3f%%", dyn_arr.mean(), 100.0 * out["val/dyn_gaussian_ratio"])

    for t_idx in sorted(per_t_stats):
        stats_t = per_t_stats[t_idx]
        obs_vis_mean = float(np.mean(stats_t["obs_vis_ratio"])) if stats_t["obs_vis_ratio"] else 0.0
        prop_support_mean = (
            float(np.mean(stats_t["propagated_support_ratio"]))
            if stats_t["propagated_support_ratio"] else 0.0
        )
        prior_conf_mean = float(np.mean(stats_t["prior_conf_mean"])) if stats_t["prior_conf_mean"] else 0.0
        gs_rgb_mean = float(np.mean(stats_t["gs_rgb_mean"])) if stats_t["gs_rgb_mean"] else 0.0
        pred_rgb_mean = float(np.mean(stats_t["pred_rgb_mean"])) if stats_t["pred_rgb_mean"] else 0.0
        logger.info(
            "Per-frame RGB stats t=%d: obs_vis=%.2f%% prop_support=%.2f%% prior_conf=%.4f gs_rgb=%.4f pred_rgb=%.4f",
            t_idx,
            100.0 * obs_vis_mean,
            100.0 * prop_support_mean,
            prior_conf_mean,
            gs_rgb_mean,
            pred_rgb_mean,
        )
        out[f"val/t{t_idx}_obs_vis_ratio"] = obs_vis_mean
        out[f"val/t{t_idx}_propagated_support_ratio"] = prop_support_mean
        out[f"val/t{t_idx}_prior_conf_mean"] = prior_conf_mean
        out[f"val/t{t_idx}_gs_rgb_mean"] = gs_rgb_mean
        out[f"val/t{t_idx}_pred_rgb_mean"] = pred_rgb_mean

    logger.info("\n%s", metrics.summary_table())
    return out
