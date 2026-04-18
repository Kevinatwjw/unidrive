"""Model forward pass and per-view rendering context builder.

Shared by both train_step and validate_epoch.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.nn.parallel import DistributedDataParallel as DDP

from losses import Occ2GaussianCriterion

from .rendering import render_gaussians
from .runtime import ego2camera_w2c
from .scene_assembly import attach_shs_for_render, decouple_frame_gs
from .types import ForwardOutputs, PreparedBatch, ViewContext


# ---------------------------------------------------------------------------
# RGB supervision helpers (inlined from rgb_supervision.py)
# ---------------------------------------------------------------------------

def rgb_stage_enabled(epoch_idx: int, start_epoch: int) -> bool:
    """Interpret ``rgb_pass_start_epoch`` as 1-based for YAML readability."""
    return (epoch_idx + 1) >= max(int(start_epoch), 1)


def build_rgb_supervision_masks(
    *,
    batch: dict[str, Any],
    b_idx: int,
    t_idx: int,
    v_idx: int,
    intrinsics: Tensor,
    image_hw: tuple[int, int],
    device: torch.device,
    criterion: Occ2GaussianCriterion | None = None,
    ignore_sky_in_rgb: bool = True,
) -> tuple[Tensor, dict[str, Tensor]]:
    if criterion is not None:
        ignore_sky_in_rgb = bool(criterion.config.ignore_sky_in_rgb)

    supervision_mask = torch.ones(
        (1, 1, image_hw[0], image_hw[1]), device=device, dtype=intrinsics.dtype,
    )
    sky_ratio = torch.tensor(0.0, device=device)
    if "sky_mask" in batch and ignore_sky_in_rgb:
        sky = batch["sky_mask"][b_idx, t_idx, v_idx].unsqueeze(0).unsqueeze(0).to(
            device=device, dtype=supervision_mask.dtype,
        )
        sky_ratio = sky.mean().detach()
        supervision_mask = supervision_mask * (1.0 - sky)

    logs = {
        "mask/rgb_valid_ratio": supervision_mask.mean().detach(),
        "mask/sky_ratio": sky_ratio,
    }
    return supervision_mask, logs


def attach_frame_rgb_aux(
    *,
    frame_gs: list[dict[str, Tensor]],
    raw_outputs: dict[str, Tensor],
) -> None:
    """Attach RGB auxiliary fields from forward outputs to frame_gs."""
    rgb_aux = raw_outputs.get("rgb_aux")
    if not isinstance(rgb_aux, dict):
        return
    decode_batch = rgb_aux.get("decode_batch_idxs")

    aux_specs = (("visible_query_mask", "visible_query_mask"),)
    aux_tensors = {
        scene_key: rgb_aux.get(aux_key)
        for aux_key, scene_key in aux_specs
        if isinstance(rgb_aux.get(aux_key), Tensor)
    }
    for frame in frame_gs:
        num_queries = int(frame["xyz"].shape[0])
        if num_queries == 0:
            continue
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


def apply_semantic_dropout(
    sem_labels: Tensor,
    batch_idxs: Tensor,  # noqa: ARG001
    coords: Tensor,
    noise_rate: float,
    num_classes: int,
    voxel_size: float,
    origin: Tensor,
) -> Tensor:
    """Curriculum + spatial-aware semantic dropout (stable near, noisy far)."""
    device = sem_labels.device
    N = sem_labels.shape[0]
    noise_prob = torch.full((N,), noise_rate, device=device)
    origin_xy = origin[:2].to(coords.dtype).to(device)
    centers_xy = (coords[:, :2].float() + 0.5) * voxel_size + origin_xy
    dist = torch.linalg.norm(centers_xy, dim=-1)
    dist_factor = torch.clamp((dist - 20.0) / 40.0, 0.0, 1.0)
    noise_prob = (noise_prob + noise_rate * 0.5 * dist_factor).clamp(max=0.3)
    noise_mask = torch.rand(N, device=device) < noise_prob
    rand_labels = torch.randint(0, num_classes, (N,), device=device)
    return torch.where(noise_mask, rand_labels, sem_labels)


# ---------------------------------------------------------------------------
# Model forward (shared by train and val)
# ---------------------------------------------------------------------------

def _prepare_reference_inputs(
    prepared: PreparedBatch,
    raw_model: nn.Module,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    ref_images = ref_cameras = ref_intrinsics = ref_sky_masks = precomputed_feat = None

    if getattr(raw_model, "enable_rgb", False) and prepared.gt_images is not None:
        ref_images = prepared.gt_images[:, 0, :, :, :, :]
        ref_s2e = prepared.sensor2ego[:, 0, :, :, :]
        ref_cameras = torch.inverse(ref_s2e)

        ref_K = prepared.intrinsics[:, 0, :, :, :]
        ref_K_4x4 = torch.eye(4, device=prepared.device, dtype=ref_K.dtype)
        ref_K_4x4 = ref_K_4x4.unsqueeze(0).unsqueeze(0).expand(prepared.B, prepared.V, -1, -1).clone()
        ref_K_4x4[:, :, :3, :3] = ref_K
        ref_intrinsics = ref_K_4x4
        sky_mask = prepared.raw_batch.get("sky_mask")
        if sky_mask is not None:
            ref_sky_masks = sky_mask[:, 0].to(prepared.device)

        if raw_model.rgb_encoder is not None and raw_model.rgb_encoder.fully_frozen:
            with torch.no_grad():
                precomputed_feat, *_ = raw_model.rgb_encoder(
                    ref_images.to(prepared.device), return_backbone_features=False,
                )
                precomputed_feat = precomputed_feat.detach()
            torch.cuda.empty_cache()

    return ref_images, ref_cameras, ref_intrinsics, ref_sky_masks, precomputed_feat


def prepare_forward_outputs(
    model: nn.Module,
    prepared: PreparedBatch,
    *,
    sem_input: Tensor,
    count_warmup_alpha: float = 1.0,
) -> ForwardOutputs:
    raw_model = model.module if isinstance(model, DDP) else model
    ref_images, ref_cameras, ref_intrinsics, ref_sky_masks, precomputed_feat = (
        _prepare_reference_inputs(prepared, raw_model)
    )
    raw_outputs = model(
        sem_ids=sem_input,
        coords=prepared.coords,
        bev_map=prepared.bev_map,
        batch_idxs=prepared.batch_idxs,
        ref_images=ref_images,
        ref_cameras=ref_cameras,
        ref_intrinsics=ref_intrinsics,
        ref_sky_masks=ref_sky_masks,
        ego2global=prepared.ego2global,
        T=prepared.T,
        precomputed_img_feat=precomputed_feat,
        count_warmup_alpha=count_warmup_alpha,
    )
    gs_all, voxel_stats = raw_model.gaussian_adapter(raw_outputs, prepared.coords, return_stats=True)
    num_frames = prepared.B * prepared.T
    frame_gs = decouple_frame_gs(gs_all, prepared.sem_labels, prepared.batch_idxs, num_frames, raw_model.num_queries)
    attach_frame_rgb_aux(frame_gs=frame_gs, raw_outputs=raw_outputs)
    return ForwardOutputs(
        raw_model=raw_model,
        raw_outputs=raw_outputs,
        gs_all=gs_all,
        voxel_stats=voxel_stats,
        frame_gs=frame_gs,
    )


# ---------------------------------------------------------------------------
# Per-view rendering context builder (shared by train and val)
# ---------------------------------------------------------------------------

def build_view_context(
    *,
    prepared: PreparedBatch,
    forward_outputs: ForwardOutputs,
    criterion: Occ2GaussianCriterion | None,
    scene_gs: dict[str, Tensor],
    b_idx: int,
    t_idx: int,
    v_idx: int,
    semantic_dim: int,
    rgb_enabled: bool,
) -> ViewContext:
    """Build all inputs needed for per-view loss computation or validation."""
    raw_model = forward_outputs.raw_model
    raw_outputs = forward_outputs.raw_outputs
    s2e = prepared.sensor2ego[b_idx, t_idx, v_idx]
    w2c = ego2camera_w2c(s2e)
    K_cam = prepared.intrinsics[b_idx, t_idx, v_idx]

    scene_gs = attach_shs_for_render(scene_gs)
    render_out = render_gaussians(
        gs_dict=scene_gs,
        viewmat=w2c,
        K=K_cam,
        image_hw=(prepared.H, prepared.W),
        bg_color=torch.zeros(3, device=prepared.device),
        semantic_dim=semantic_dim,
        enable_rgb=rgb_enabled,
        sh_degree=3,
    )

    if raw_model.sky_model is not None:
        from models.sky import render_sky_from_template
        frame_idx = b_idx * prepared.T + t_idx
        sky_template_all = raw_outputs.get("sky_template")
        sky_template = {}
        if isinstance(sky_template_all, dict):
            for key, value in sky_template_all.items():
                if isinstance(value, Tensor) and value.shape[0] > frame_idx:
                    sky_template[key] = value[frame_idx]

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
        scene_alpha = render_out.get("alpha_shared", torch.zeros_like(sky_render["sky_alpha"]))
        scene_rgb = render_out.get("rgb", torch.zeros_like(sky_render["sky_rgb_raw"]))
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

    pred_rgb_view: Tensor | None = None
    if "rgb" in render_out and rgb_enabled:
        pred_rgb_view = render_out["rgb"].unsqueeze(0)
        pred_view["rgb"] = pred_rgb_view
    if "rgb" in scene_gs:
        pred_view["gs_rgb"] = scene_gs["rgb"]
    if "opacity" in scene_gs:
        pred_view["opacity"] = scene_gs["opacity"]
    for key in ("scene_rgb", "scene_alpha", "sky_rgb", "sky_alpha"):
        if key in render_out:
            pred_view[key] = render_out[key].unsqueeze(0)

    batch_view: dict[str, Any] = {"gt_rgb": gt_img.unsqueeze(0)}

    rgb_supervision_mask, mask_logs = build_rgb_supervision_masks(
        batch=prepared.raw_batch, b_idx=b_idx, t_idx=t_idx, v_idx=v_idx,
        intrinsics=K_cam, image_hw=(prepared.H, prepared.W),
        criterion=criterion, device=prepared.device,
    )

    raw_batch = prepared.raw_batch
    occ_proj_mask = None
    if "occ_proj_mask" in raw_batch:
        occ_proj_mask = raw_batch["occ_proj_mask"][b_idx, t_idx, v_idx].unsqueeze(0).to(
            device=prepared.device, dtype=rgb_supervision_mask.dtype,
        )
        rgb_supervision_mask = rgb_supervision_mask * occ_proj_mask
        mask_logs["mask/occ_proj_valid_ratio"] = occ_proj_mask.mean().detach()
    batch_view["rgb_supervision_mask"] = rgb_supervision_mask
    if occ_proj_mask is not None:
        batch_view["occ_proj_mask"] = occ_proj_mask

    if "lidar_depth" in raw_batch:
        lidar_depth = raw_batch["lidar_depth"][b_idx, t_idx, v_idx].unsqueeze(0).to(prepared.device)
        if occ_proj_mask is not None:
            lidar_depth = lidar_depth * occ_proj_mask
        batch_view["lidar_depth"] = lidar_depth
    if "sem_mask_2d" in raw_batch:
        gt_semantic = raw_batch["sem_mask_2d"][b_idx, t_idx, v_idx].unsqueeze(0).to(prepared.device).long()
        if occ_proj_mask is not None:
            valid_sem = occ_proj_mask.squeeze(1) > 0.5
            gt_semantic = gt_semantic.masked_fill(~valid_sem, 0)
        batch_view["gt_semantic"] = gt_semantic
    if "dynamic_mask" in raw_batch:
        dynamic_mask = raw_batch["dynamic_mask"][b_idx, t_idx, v_idx].unsqueeze(0).to(prepared.device)
        if occ_proj_mask is not None:
            dynamic_mask = dynamic_mask * occ_proj_mask.squeeze(1)
        batch_view["dynamic_mask"] = dynamic_mask
    if "sky_mask" in raw_batch:
        batch_view["sky_mask"] = raw_batch["sky_mask"][b_idx, t_idx, v_idx].unsqueeze(0).unsqueeze(0).to(prepared.device)
    if "dense_normal" in raw_batch:
        dense_normal = raw_batch["dense_normal"][b_idx, t_idx, v_idx].unsqueeze(0).to(prepared.device)
        if occ_proj_mask is not None:
            dense_normal = dense_normal * occ_proj_mask
        batch_view["dense_normal"] = dense_normal
    batch_view["intrinsics"] = K_cam.unsqueeze(0)

    geom_visible_mask = render_out.get("alpha_shared", render_out["depth"]).unsqueeze(0)
    if "query_keep" in scene_gs:
        struct_active_mask = (scene_gs["query_keep"] > 0.5).float()
    elif "importance" in scene_gs:
        struct_active_mask = (scene_gs["importance"] > 0.0).float()
    else:
        struct_active_mask = torch.ones_like(scene_gs["xyz"][:, :1])
    visible_query_mask = scene_gs.get("visible_query_mask", struct_active_mask.new_zeros(struct_active_mask.shape))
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
        "geom_visible_mask": geom_visible_mask,
        "struct_active_mask": struct_active_mask,
        "visible_query_mask": visible_query_mask,
    }
    batch_view.update(mask_dict)

    return ViewContext(
        w2c=w2c,
        K_cam=K_cam,
        pred_view=pred_view,
        batch_view=batch_view,
        mask_dict=mask_dict,
        mask_logs=mask_logs,
        render_out=render_out,
        gt_rgb=gt_img,
        pred_rgb=pred_rgb_view.squeeze(0) if pred_rgb_view is not None else None,
        dense_pred_rgb=None,
    )
