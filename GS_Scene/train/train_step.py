"""Single training step: forward + per-view render + loss computation."""

from __future__ import annotations

import logging
import random
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.nn.parallel import DistributedDataParallel as DDP

from losses import LossBundle, Occ2GaussianCriterion
from losses.structural_loss import lift_2d_mask_to_gaussians
from utils.aggregator import compute_lifespan_loss

from .batch import prepare_train_batch
from .forward import (
    apply_semantic_dropout,
    build_view_context,
    prepare_forward_outputs,
    rgb_stage_enabled,
)
from .logging_utils import accumulate_bundle_logs, count_query_keep
from .rendering import render_gaussians
from .scene_assembly import assemble_scene_for_render, extract_dynamic_only_gs
from .temporal_losses import (
    compute_temporal_bundle,
    dynamic_temporal_consistency_loss,
    scene_flow_regularization,
)
from .types import TrainStepConfig

logger = logging.getLogger("train")


def train_step(
    model: nn.Module,
    criterion: Occ2GaussianCriterion,
    batch: dict[str, Any],
    device: torch.device,
    cfg: TrainStepConfig,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Forward + per-view rendering + loss for one batch.

    Args:
        model: The main model (possibly DDP-wrapped).
        criterion: Loss orchestrator.
        batch: Raw data batch from dataloader.
        device: Target device.
        cfg: All step hyperparameters from phase scheduler.

    Returns:
        (total_loss, detached_log_dict)
    """
    prepared = prepare_train_batch(batch, device)
    raw_batch = prepared.raw_batch
    B, T = prepared.B, prepared.T

    temporal_dynamic_ratio = float(criterion.config.temporal_dynamic)
    temporal_dyn_aux_ratio = float(criterion.config.temporal_dyn_aux)
    temporal_warp_ratio = float(criterion.config.temporal_warp)
    temporal_scene_flow_ratio = float(criterion.config.temporal_scene_flow)
    temporal_lifespan_ratio = float(criterion.config.temporal_lifespan)

    if T > 1 and temporal_dynamic_ratio > 0 and prepared.ego2global is None:
        raise KeyError("Missing 'ego2global_mat' for temporal dynamic loss.")

    raw_model = model.module if isinstance(model, DDP) else model

    if cfg.sem_noise_rate > 0 and model.training:
        sem_input = apply_semantic_dropout(
            prepared.sem_labels, prepared.batch_idxs, prepared.coords,
            cfg.sem_noise_rate, cfg.num_sem_classes,
            raw_model.gaussian_adapter.voxel_size,
            raw_model.gaussian_adapter.origin,
        )
    else:
        sem_input = prepared.sem_labels

    count_warmup_alpha = criterion.count_warmup_scale(cfg.epoch)
    forward_outputs = prepare_forward_outputs(
        model,
        prepared,
        sem_input=sem_input,
        count_warmup_alpha=count_warmup_alpha,
    )
    raw_model = forward_outputs.raw_model
    raw_outputs = forward_outputs.raw_outputs
    gs_all = forward_outputs.gs_all
    voxel_stats = forward_outputs.voxel_stats

    total_loss = torch.tensor(0.0, device=device)
    log_dict: dict[str, Tensor] = {}

    # ---- Structural (3D) losses ----
    pred_3d: dict[str, Any] = {
        "voxel_feat": raw_outputs["sem"],
        "voxel_prob": voxel_stats["voxel_prob"],
        "voxel_sem": voxel_stats["voxel_sem"],
        "query_occ": voxel_stats.get("query_occ"),
        "opacity": voxel_stats.get("opacity"),
        "query_keep": voxel_stats.get("query_keep"),
        "keep_ratio": voxel_stats.get("keep_ratio"),
        "importance": voxel_stats.get("importance"),
        "scales": gs_all["scale"],
        "flat_up_alignment": gs_all.get("flat_up_alignment"),
        "flat_vertical_extent": gs_all.get("flat_vertical_extent"),
        "voxel_types": raw_batch["voxel_types"].to(device),
    }

    _log_struct_diagnostics(log_dict, raw_outputs, raw_model, gs_all, voxel_stats, device)

    batch_3d: dict[str, Any] = {
        "voxel_label": prepared.sem_labels,
        "epoch": torch.tensor(cfg.epoch, device=device, dtype=torch.long),
    }
    struct_bundle = criterion.compute_struct_losses(pred_3d, batch_3d)
    weighted_loss_3d = cfg.struct_weight * struct_bundle.total
    total_loss = total_loss + weighted_loss_3d / cfg.grad_accum_steps
    log_dict.update(struct_bundle.to_log_dict())
    log_dict["loss/struct_total"] = weighted_loss_3d.detach()

    # ---- Rendering (2D) losses ----
    frame_gs = forward_outputs.frame_gs

    temporal_raw_items: dict[str, Tensor] = {}
    temporal_diag: dict[str, Tensor] = {}
    if temporal_dynamic_ratio > 0 and T > 1 and cfg.temporal_weight > 0:
        temporal_raw_items["dynamic"] = dynamic_temporal_consistency_loss(
            frame_gs=frame_gs, B=B, T=T,
            ego2global=prepared.ego2global,
            max_points=cfg.temporal_dynamic_max_points,
        )

    timestamps: Tensor | None = None
    if T > 1:
        timestamps = raw_batch.get("timestamps_dggt")
        if timestamps is None:
            raise KeyError("Missing 'timestamps_dggt' for multi-frame training.")
        timestamps = timestamps.to(device=device, dtype=torch.float32)

    sampled_views = random.sample(
        list(range(prepared.V)), min(cfg.num_views_per_iter, prepared.V),
    )
    use_budget_mask_now = bool(
        cfg.train_render_use_budget_mask
        and cfg.epoch >= max(int(cfg.train_render_budget_warmup_epochs), 0)
    )

    n_render_calls = 0
    n_render_total = len(sampled_views) * (B * T) * cfg.grad_accum_steps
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
                frame_gs=frame_gs, target_t_idx=t_idx, T=T, b_idx=b_idx,
                timestamps=(timestamps[b_idx] if timestamps is not None else None),
                ego2global=prepared.ego2global,
                target_ego2global_inv=target_ego2global_inv,
                render_max_distance=cfg.render_max_distance,
                render_max_gaussians=cfg.render_max_gaussians,
                use_budget_mask=use_budget_mask_now,
                temporal_decay_enabled=cfg.temporal_decay_enabled,
                dyn_tau_hi=cfg.dyn_tau_hi, dyn_tau_lo=cfg.dyn_tau_lo,
                static_crossframe_pool=cfg.static_crossframe_pool,
            )
            if scene_gs.get("xyz") is None or scene_gs["xyz"].shape[0] == 0:
                raise RuntimeError(f"Empty scene_gs at b={b_idx}, t={t_idx}.")
            rendered_scene_counts.append(int(scene_gs["xyz"].shape[0]))

            for v_idx in sampled_views:
                view_ctx = build_view_context(
                    prepared=prepared, forward_outputs=forward_outputs,
                    criterion=criterion, scene_gs=scene_gs,
                    b_idx=b_idx, t_idx=t_idx, v_idx=v_idx,
                    semantic_dim=cfg.semantic_dim,
                    rgb_enabled=rgb_stage_enabled(cfg.epoch, int(criterion.config.rgb_pass_start_epoch)),
                )

                # Warp inputs
                if prepared.V > 1 and temporal_warp_ratio > 0 and cfg.temporal_weight > 0:
                    tgt_v_idx = (v_idx + 1) % prepared.V
                    tgt_s2e = prepared.sensor2ego[b_idx, t_idx, tgt_v_idx]
                    src_s2e = prepared.sensor2ego[b_idx, t_idx, v_idx]
                    T_src2tgt = torch.inverse(tgt_s2e) @ src_s2e
                    inv_K_src = torch.eye(4, device=device, dtype=view_ctx.K_cam.dtype)
                    inv_K_src[:3, :3] = torch.inverse(view_ctx.K_cam)
                    K_tgt_4x4 = torch.eye(4, device=device, dtype=prepared.intrinsics.dtype)
                    K_tgt_4x4[:3, :3] = prepared.intrinsics[b_idx, t_idx, tgt_v_idx]
                    view_ctx.batch_view["warp_src_rgb"] = view_ctx.gt_rgb.unsqueeze(0)
                    view_ctx.batch_view["warp_tgt_rgb"] = prepared.gt_images[b_idx, t_idx, tgt_v_idx].unsqueeze(0)
                    view_ctx.batch_view["warp_inv_K_src"] = inv_K_src.unsqueeze(0)
                    view_ctx.batch_view["warp_K_tgt"] = K_tgt_4x4.unsqueeze(0)
                    view_ctx.batch_view["warp_T_src2tgt"] = T_src2tgt.unsqueeze(0)

                render_bundle = criterion.compute_render_losses(
                    view_ctx.pred_view, view_ctx.batch_view,
                )
                weighted_render = cfg.render_weight * render_bundle.total
                total_loss = total_loss + weighted_render / n_render_total
                n_render_calls += 1
                render_bundle_total_sum = render_bundle_total_sum + render_bundle.total.detach()
                accumulate_bundle_logs(view_log_sums, bundle=render_bundle)
                accumulate_bundle_logs(view_log_sums, extra_logs=view_ctx.mask_logs)

                # Warp loss (diagnostic only, detached)
                if prepared.V > 1 and temporal_warp_ratio > 0 and cfg.temporal_weight > 0:
                    loss_warp = criterion.warp_loss(
                        render_depth=view_ctx.pred_view["depth"],
                        src_rgb=view_ctx.batch_view["warp_src_rgb"],
                        tgt_rgb=view_ctx.batch_view["warp_tgt_rgb"],
                        inv_K_src=view_ctx.batch_view["warp_inv_K_src"],
                        K_tgt=view_ctx.batch_view["warp_K_tgt"],
                        T_src2tgt=view_ctx.batch_view["warp_T_src2tgt"],
                    )
                    temporal_view_sums["warp"] = temporal_view_sums.get(
                        "warp", torch.zeros(1, device=device),
                    ) + loss_warp.detach()

                # Dynamic supervision
                _temporal_dyn_sup = float(criterion.config.temporal_dyn_sup)
                _run_dyn_sup = (
                    _temporal_dyn_sup > 0
                    and cfg.temporal_weight > 0
                    and "dynamic_mask" in raw_batch
                    and (cfg.dyn_aux_every_n <= 1 or cfg.global_step % cfg.dyn_aux_every_n == 0)
                )
                if _run_dyn_sup:
                    fi = b_idx * T + t_idx
                    gs_fi = frame_gs[fi]
                    if "dyn_logits" in gs_fi and gs_fi["dyn_logits"].shape[0] > 0:
                        dyn_mask_bt = raw_batch["dynamic_mask"][b_idx, t_idx].to(device)
                        intrinsics_bt = prepared.intrinsics[b_idx, t_idx]
                        sensor2ego_bt = prepared.sensor2ego[b_idx, t_idx]
                        with torch.no_grad():
                            dyn_target = lift_2d_mask_to_gaussians(
                                gs_xyz=gs_fi["xyz"], dynamic_mask=dyn_mask_bt,
                                intrinsics=intrinsics_bt, sensor2ego=sensor2ego_bt,
                            )
                        loss_dyn_sup = criterion.dyn_supervision_loss(gs_fi["dyn_logits"], dyn_target)
                        total_loss = (
                            total_loss
                            + cfg.temporal_weight * _temporal_dyn_sup * loss_dyn_sup / n_render_total
                        )
                        view_log_sums["dyn/sup_loss"] = view_log_sums.get(
                            "dyn/sup_loss", torch.zeros(1, device=device),
                        ) + loss_dyn_sup.detach()
                        view_log_sums["dyn/target_dyn_ratio"] = view_log_sums.get(
                            "dyn/target_dyn_ratio", torch.zeros(1, device=device),
                        ) + dyn_target.mean().detach()
                        if "dyn_prob" in gs_fi:
                            view_log_sums["dyn/pred_prob_mean"] = view_log_sums.get(
                                "dyn/pred_prob_mean", torch.zeros(1, device=device),
                            ) + gs_fi["dyn_prob"].mean().detach()

                # Dynamic aux rendering
                _run_dyn_aux = (
                    temporal_dyn_aux_ratio > 0
                    and "sem_mask_2d" in raw_batch
                    and "dynamic_mask" in raw_batch
                    and (cfg.dyn_aux_every_n <= 1 or cfg.global_step % cfg.dyn_aux_every_n == 0)
                    and cfg.temporal_weight > 0
                )
                if _run_dyn_aux:
                    dyn_gs = extract_dynamic_only_gs(scene_gs, frame_gs, t_idx, b_idx, T)
                    n_dyn = dyn_gs["xyz"].shape[0] if "xyz" in dyn_gs else 0
                    if n_dyn > 0:
                        dyn_render = render_gaussians(
                            gs_dict=dyn_gs, viewmat=view_ctx.w2c, K=view_ctx.K_cam,
                            image_hw=(prepared.H, prepared.W),
                            bg_color=torch.zeros(3, device=device),
                            semantic_dim=cfg.semantic_dim, enable_rgb=False,
                        )
                        dyn_sem_pred = dyn_render["semantic"]
                        gt_sem_2d = raw_batch["sem_mask_2d"][b_idx, t_idx, v_idx].to(device).long()
                        dyn_mask_2d = raw_batch["dynamic_mask"][b_idx, t_idx, v_idx].to(device)
                        dyn_valid = dyn_mask_2d > 0.5
                        if dyn_valid.any():
                            dyn_logits_2d = dyn_sem_pred[:, dyn_valid].T
                            dyn_gt = gt_sem_2d[dyn_valid]
                            loss_dyn_aux_sem = F.cross_entropy(
                                dyn_logits_2d, dyn_gt.clamp(0, cfg.semantic_dim - 1),
                                ignore_index=0,
                            )
                            view_log_sums["dyn_aux/loss_sem"] = view_log_sums.get(
                                "dyn_aux/loss_sem", torch.zeros(1, device=device),
                            ) + loss_dyn_aux_sem.detach()
                            temporal_view_sums["dyn_aux"] = temporal_view_sums.get(
                                "dyn_aux", torch.zeros(1, device=device),
                            ) + loss_dyn_aux_sem.detach()
                    view_log_sums["dyn_aux/n_gaussians"] = view_log_sums.get(
                        "dyn_aux/n_gaussians", torch.zeros(1, device=device),
                    ) + torch.tensor(float(n_dyn), device=device)

    # ---- Temporal losses ----
    if n_render_calls > 0:
        if temporal_warp_ratio > 0 and cfg.temporal_weight > 0:
            temporal_raw_items["warp"] = temporal_view_sums.get(
                "warp", torch.zeros(1, device=device),
            ) / n_render_calls
        if temporal_dyn_aux_ratio > 0 and cfg.temporal_weight > 0:
            temporal_raw_items["dyn_aux"] = temporal_view_sums.get(
                "dyn_aux", torch.zeros(1, device=device),
            ) / n_render_calls
            if "dyn_aux/n_gaussians" in view_log_sums:
                temporal_diag["dyn_aux/n_gaussians"] = view_log_sums["dyn_aux/n_gaussians"] / n_render_calls

    if temporal_scene_flow_ratio > 0 and T > 1 and cfg.temporal_weight > 0:
        temporal_raw_items["scene_flow"] = scene_flow_regularization(
            frame_gs=frame_gs, B=B, T=T, ego2global=prepared.ego2global,
        )

    if T > 1 and "gamma" in gs_all and temporal_lifespan_ratio > 0 and cfg.temporal_weight > 0:
        temporal_raw_items["lifespan"] = compute_lifespan_loss(gs_all["gamma"])

    temporal_bundle = (
        compute_temporal_bundle(criterion, temporal_raw_items, temporal_diag)
        if temporal_raw_items or temporal_diag
        else LossBundle.empty(total_loss, name="temporal")
    )
    weighted_temporal = cfg.temporal_weight * temporal_bundle.total
    total_loss = total_loss + weighted_temporal / cfg.grad_accum_steps

    # ---- Aggregate log_dict ----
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
    weighted_render_total = cfg.render_weight * render_raw_avg
    log_dict["loss/render_total"] = weighted_render_total.detach()
    log_dict["loss/temporal_total"] = weighted_temporal.detach()
    log_dict["loss/total"] = (
        weighted_render_total.detach() + weighted_temporal.detach() + weighted_loss_3d.detach()
    )

    detached_log_dict: dict[str, Tensor | float | int] = {}
    for k, v in log_dict.items():
        detached_log_dict[k] = v.detach() if isinstance(v, Tensor) else v
    return total_loss, detached_log_dict


# ---------------------------------------------------------------------------
# Diagnostic logging helpers (keep train_step readable)
# ---------------------------------------------------------------------------

def _log_struct_diagnostics(
    log_dict: dict[str, Tensor],
    raw_outputs: dict[str, Any],
    raw_model: nn.Module,
    gs_all: dict[str, Tensor],
    voxel_stats: dict[str, Tensor],
    device: torch.device,
) -> None:
    if "decode_coords" in raw_outputs:
        log_dict["rgb/num_decode_voxels"] = torch.tensor(
            float(raw_outputs["decode_coords"].shape[0]), device=device,
        )
    log_dict["rgb/num_queries"] = torch.tensor(float(raw_model.num_queries), device=device)
    generated = float(gs_all["xyz"].shape[0])
    generated_t = torch.tensor(generated, device=device)
    log_dict["struct/generated_gaussian_count"] = generated_t
    decode_voxel_count = raw_outputs.get("decode_coords")
    if isinstance(decode_voxel_count, Tensor) and decode_voxel_count.shape[0] > 0:
        log_dict["struct/generated_gaussian_per_voxel"] = generated_t / float(decode_voxel_count.shape[0])

    query_keep_stats = voxel_stats.get("query_keep")
    keep_count, keep_ratio_actual = count_query_keep(query_keep_stats)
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
    importance = voxel_stats.get("importance")
    if importance is not None:
        log_dict["struct/importance_mean"] = importance.mean().detach()
    opacity = voxel_stats.get("opacity")
    if opacity is not None:
        log_dict["render/query_opacity_mean"] = opacity.mean().detach()
    if query_keep_stats is not None:
        hard_keep = query_keep_stats.float()
        log_dict["struct/hard_keep_count_mean"] = hard_keep.sum(dim=1).mean().detach()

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
