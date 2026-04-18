"""Validation epoch: render all views and compute metrics."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from utils.metrics import ValidationMetrics
from utils.result_export import ValidationResultExporter

from .batch import prepare_val_batch
from .forward import build_view_context, prepare_forward_outputs, rgb_stage_enabled
from .logging_utils import frame_budget_keep_count, safe_tensor_mean, tensor_stats_line
from .scene_assembly import assemble_scene_for_render

logger = logging.getLogger("train")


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
    use_budget_mask: bool = True,
    collect_budgeted_diagnostics: bool = False,
    temporal_decay_enabled: bool = True,
    rgb_pass_start_epoch: int = 0,
    dyn_tau_hi: float = 0.5,
    dyn_tau_lo: float = 0.5,
    static_crossframe_pool: bool = True,
) -> dict[str, float]:
    """Unified validation metric evaluation."""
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

    for batch_idx, batch in enumerate(dataloader):
        if max_batches > 0 and batch_idx >= max_batches:
            break

        prepared = prepare_val_batch(batch, device)
        B, T, V = prepared.B, prepared.T, prepared.V

        if exporter is not None and batch_idx == exporter.anchor_batch:
            if exporter.anchor_b >= B or exporter.anchor_t >= T or exporter.anchor_view >= V:
                raise ValueError(
                    f"Invalid anchor index: (batch={exporter.anchor_batch}, "
                    f"b={exporter.anchor_b}, t={exporter.anchor_t}, "
                    f"v={exporter.anchor_view}) with B={B}, T={T}, V={V}"
                )

        forward_outputs = prepare_forward_outputs(
            model,
            prepared,
            sem_input=prepared.sem_labels,
            count_warmup_alpha=1.0,
        )
        raw_model = forward_outputs.raw_model
        raw_outputs = forward_outputs.raw_outputs
        gs_all = forward_outputs.gs_all
        metrics.update_3d_semantic(raw_outputs["sem"], prepared.sem_labels)

        frame_gs = forward_outputs.frame_gs
        for frame in frame_gs:
            generated_gauss_counts.append(int(frame["xyz"].shape[0]))
            budget_keep_gauss_counts.append(frame_budget_keep_count(frame))

        timestamps: Tensor | None = None
        if T > 1:
            timestamps = batch.get("timestamps_dggt")
            if timestamps is None:
                raise KeyError("Missing 'timestamps_dggt' for multi-frame validation.")
            timestamps = timestamps.to(device=device, dtype=torch.float32)

        eval_views = list(range(min(num_views, V)))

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
                    render_max_distance=render_max_distance,
                    render_max_gaussians=render_max_gaussians,
                    use_budget_mask=use_budget_mask,
                    temporal_decay_enabled=temporal_decay_enabled,
                    dyn_tau_hi=dyn_tau_hi, dyn_tau_lo=dyn_tau_lo,
                    static_crossframe_pool=static_crossframe_pool,
                )
                if scene_gs.get("xyz") is None or scene_gs["xyz"].shape[0] == 0:
                    raise RuntimeError(f"Empty scene_gs in validation at b={b_idx}, t={t_idx}.")
                gauss_counts.append(int(scene_gs["xyz"].shape[0]))

                if collect_budgeted_diagnostics and not use_budget_mask:
                    budgeted_scene_gs = assemble_scene_for_render(
                        frame_gs=frame_gs, target_t_idx=t_idx, T=T, b_idx=b_idx,
                        timestamps=(timestamps[b_idx] if timestamps is not None else None),
                        ego2global=prepared.ego2global,
                        target_ego2global_inv=target_ego2global_inv,
                        render_max_distance=render_max_distance,
                        render_max_gaussians=render_max_gaussians,
                        use_budget_mask=True,
                        temporal_decay_enabled=temporal_decay_enabled,
                        dyn_tau_hi=dyn_tau_hi, dyn_tau_lo=dyn_tau_lo,
                        static_crossframe_pool=static_crossframe_pool,
                    )
                    budgeted_gauss_counts.append(int(budgeted_scene_gs["xyz"].shape[0]))

                fi_count = b_idx * T + t_idx
                gs_fi = frame_gs[fi_count]
                if gs_fi["xyz"].shape[0] > 0:
                    if "dyn_prob" not in gs_fi:
                        raise KeyError("Missing 'dyn_prob' in frame gs during validation.")
                    n_dyn_count = int((gs_fi["dyn_prob"].squeeze(-1) >= 0.5).sum().item())
                    dyn_gauss_counts.append(n_dyn_count)

                _collect_per_t_stats(per_t_stats, gs_fi, scene_gs, t_idx)

                if export_ply and exporter is not None and batch_idx == exporter.anchor_batch and b_idx == exporter.anchor_b:
                    scene_name = batch["scene_names"][b_idx]
                    token = batch["tokens"][b_idx][t_idx]
                    ply_dir = exporter.vis_root / f"epoch_{epoch:04d}" / "gaussians_3d"
                    color_mode = (
                        "semantic" if ply_color_mode == "auto" and not rgb_stage_enabled(epoch, int(rgb_pass_start_epoch))
                        else ply_color_mode
                    )
                    raw_model.gaussian_adapter.export_ply(
                        scene_gs, out_path=ply_dir / f"{scene_name}_{token}_t{t_idx:03d}.ply",
                        sem_dim=semantic_dim, color_mode=color_mode,
                    )

                for v_idx in eval_views:
                    view_ctx = build_view_context(
                        prepared=prepared, forward_outputs=forward_outputs,
                        criterion=None, scene_gs=scene_gs,
                        b_idx=b_idx, t_idx=t_idx, v_idx=v_idx,
                        semantic_dim=semantic_dim,
                        rgb_enabled=rgb_stage_enabled(epoch, int(rgb_pass_start_epoch)),
                    )
                    render_out = view_ctx.render_out
                    gt_rgb_view = view_ctx.gt_rgb
                    pred_rgb_view = view_ctx.pred_rgb
                    dense_pred_rgb = view_ctx.dense_pred_rgb
                    rgb_supervision_mask = view_ctx.mask_dict["rgb_supervision_mask"]
                    mask_logs = view_ctx.mask_logs

                    if pred_rgb_view is not None and pred_rgb_view.shape[0] == 3:
                        per_t_stats.setdefault(t_idx, _empty_per_t_stats())["pred_rgb_mean"].append(
                            float(pred_rgb_view.detach().float().mean().item()),
                        )
                        metrics.update_nvs(
                            gt_rgb_view, pred_rgb_view,
                            valid_mask=rgb_supervision_mask.squeeze(0).squeeze(0),
                        )

                    gt_sem = None
                    if "sem_mask_2d" in batch:
                        gt_sem = view_ctx.batch_view.get("gt_semantic")
                        if gt_sem is None:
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
                        batch_idx=batch_idx, b_idx=b_idx, t_idx=t_idx, v_idx=v_idx,
                    ):
                        _export_anchor(
                            exporter, epoch, batch, prepared, gs_fi, scene_gs,
                            render_out, gt_rgb_view, pred_rgb_view, dense_pred_rgb,
                            gt_sem, gt_depth, gt_normal, mask_logs, metrics,
                            b_idx, t_idx, v_idx, device,
                        )
                        exported_anchor = True

                    if exporter is not None and exporter.should_collect_sequence(
                        batch_idx=batch_idx, b_idx=b_idx, v_idx=v_idx,
                    ):
                        _collect_sequence_frame(
                            exporter, batch, prepared, render_out,
                            pred_rgb_view, gt_depth, gt_sem, gt_normal,
                            b_idx, t_idx, v_idx, device,
                        )

    if exporter is not None and not exported_anchor:
        raise RuntimeError("Validation anchor was not exported.")
    if exporter is not None:
        exporter.flush_sequence(epoch=epoch)

    return _finalize_metrics(
        metrics, generated_gauss_counts, budget_keep_gauss_counts,
        gauss_counts, budgeted_gauss_counts, dyn_gauss_counts, per_t_stats,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _empty_per_t_stats() -> dict[str, list[float]]:
    return {
        "obs_vis_ratio": [],
        "propagated_support_ratio": [],
        "prior_conf_mean": [],
        "gs_rgb_mean": [],
        "pred_rgb_mean": [],
    }


def _collect_per_t_stats(
    per_t_stats: dict[int, dict[str, list[float]]],
    gs_fi: dict[str, Tensor],
    scene_gs: dict[str, Tensor],
    t_idx: int,
) -> None:
    frame_obs_vis = gs_fi.get("visible_query_mask")
    frame_prior_conf = gs_fi.get("prior_confidence")
    frame_prop_support = gs_fi.get("propagated_support")
    if not (isinstance(frame_obs_vis, Tensor) and isinstance(frame_prior_conf, Tensor) and isinstance(frame_prop_support, Tensor)):
        return
    stats_t = per_t_stats.setdefault(t_idx, _empty_per_t_stats())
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


def _export_anchor(
    exporter: ValidationResultExporter,
    epoch: int,
    batch: dict[str, Any],
    prepared: Any,
    gs_fi: dict[str, Tensor],
    scene_gs: dict[str, Tensor],
    render_out: dict[str, Tensor],
    gt_rgb_view: Tensor,
    pred_rgb_view: Tensor | None,
    dense_pred_rgb: Tensor | None,
    gt_sem: Tensor | None,
    gt_depth: Tensor | None,
    gt_normal: Tensor | None,
    mask_logs: dict[str, Tensor],
    metrics: ValidationMetrics,
    b_idx: int,
    t_idx: int,
    v_idx: int,
    device: torch.device,
) -> None:
    scene_name = batch["scene_names"][b_idx]
    token = batch["tokens"][b_idx][t_idx]

    if "rgb" in scene_gs:
        gs_rgb = scene_gs["rgb"].detach()
        logger.info(tensor_stats_line("GS RGB stats", gs_rgb))
        near0 = (gs_rgb < 0.01).float().mean()
        logger.info("GS RGB near-zero ratio (<0.01): %.2f%%", float(100.0 * near0.item()))
    if "rgb" in render_out:
        logger.info(tensor_stats_line("Pred RGB img stats", render_out["rgb"].detach()))
    if "scene_rgb" in render_out:
        logger.info(tensor_stats_line("Scene RGB contrib", render_out["scene_rgb"].detach()))
    if "sky_rgb" in render_out:
        logger.info(tensor_stats_line("Sky RGB contrib", render_out["sky_rgb"].detach()))
    if dense_pred_rgb is not None:
        logger.info(tensor_stats_line("Dense RGB img stats", dense_pred_rgb.squeeze(0).detach()))
    if "alpha_shared" in render_out:
        logger.info(tensor_stats_line("AlphaShared stats", render_out["alpha_shared"].detach()))
    if "sky_alpha" in render_out:
        logger.info(tensor_stats_line("Sky Alpha stats", render_out["sky_alpha"].detach()))
    logger.info(
        "Gaussian counts: generated=%d budget_keep=%d rendered=%d",
        int(gs_fi["xyz"].shape[0]), frame_budget_keep_count(gs_fi), int(scene_gs["xyz"].shape[0]),
    )

    frame_sampled_pre = gs_fi.get("sampled_rgb_pre_prop")
    frame_sampled_post = gs_fi.get("sampled_rgb_post_prop")
    if frame_sampled_pre is not None:
        logger.info(tensor_stats_line("RGB pre-prop stats", frame_sampled_pre))
        logger.info("RGB pre-prop non-zero: %.2f%%", float(100.0 * (frame_sampled_pre > 0.0).float().mean().item()))
    if frame_sampled_post is not None:
        logger.info(tensor_stats_line("RGB post-prop stats", frame_sampled_post))
        logger.info("RGB post-prop non-zero: %.2f%%", float(100.0 * (frame_sampled_post > 0.0).float().mean().item()))

    frame_obs_vis = gs_fi.get("visible_query_mask")
    frame_prior_conf = gs_fi.get("prior_confidence")
    frame_prop_support = gs_fi.get("propagated_support")
    if frame_obs_vis is not None and frame_prior_conf is not None and frame_prop_support is not None:
        invisible_frame = frame_obs_vis <= 0.5
        logger.info(
            "Obs visibility: %.2f%% | Prior conf mean: %.4f",
            float(100.0 * frame_obs_vis.float().mean().item()),
            float(frame_prior_conf.float().mean().item()),
        )
        logger.info("Prior conf invisible: %.4f", float(safe_tensor_mean(frame_prior_conf, invisible_frame).item()))
        logger.info(
            "Propagated support invisible: %.2f%%",
            float(100.0 * safe_tensor_mean(frame_prop_support, invisible_frame).item()),
        )

    if "sky_mask" in batch:
        logger.info("RGB supervision ratio: %.2f%%", 100.0 * float(mask_logs["mask/rgb_valid_ratio"].item()))

    anchor_metrics = metrics.compute()
    gt_normal_for_export = None
    if gt_normal is not None:
        gn = gt_normal
        while gn.dim() > 3:
            gn = gn.squeeze(0)
        gt_normal_for_export = gn

    gt_dynamic_mask = batch["dynamic_mask"][b_idx, t_idx, v_idx].to(device) if "dynamic_mask" in batch else None
    gt_sky_mask = batch["sky_mask"][b_idx, t_idx, v_idx].to(device) if "sky_mask" in batch else None

    exporter.export(
        epoch=epoch, scene_name=scene_name, token=token,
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


def _collect_sequence_frame(
    exporter: ValidationResultExporter,
    batch: dict[str, Any],
    prepared: Any,
    render_out: dict[str, Tensor],
    pred_rgb_view: Tensor | None,
    gt_depth: Tensor | None,
    gt_sem: Tensor | None,
    gt_normal: Tensor | None,
    b_idx: int,
    t_idx: int,
    v_idx: int,
    device: torch.device,
) -> None:
    gt_normal_for_export = None
    if gt_normal is not None:
        gn = gt_normal
        while gn.dim() > 3:
            gn = gn.squeeze(0)
        gt_normal_for_export = gn

    gt_dynamic_mask = batch["dynamic_mask"][b_idx, t_idx, v_idx].to(device) if "dynamic_mask" in batch else None
    gt_sky_mask = batch["sky_mask"][b_idx, t_idx, v_idx].to(device) if "sky_mask" in batch else None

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


def _finalize_metrics(
    metrics: ValidationMetrics,
    generated_gauss_counts: list[int],
    budget_keep_gauss_counts: list[int],
    gauss_counts: list[int],
    budgeted_gauss_counts: list[int],
    dyn_gauss_counts: list[int],
    per_t_stats: dict[int, dict[str, list[float]]],
) -> dict[str, float]:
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
            out["val/budget_keep_gaussian_ratio"] = float(budget_keep_arr.sum()) / max(float(generated_arr.sum()), 1.0)

    if len(gauss_counts) == 0:
        raise RuntimeError("Validation got no gaussian-count samples.")
    gauss_arr = np.asarray(gauss_counts, dtype=np.int64)
    out["val/gaussian_count_mean"] = float(gauss_arr.mean())
    out["val/gaussian_count_p95"] = float(np.percentile(gauss_arr, 95))
    out["val/gaussian_count_max"] = float(gauss_arr.max())

    if generated_arr is not None:
        logger.info(
            "Gaussians: gen(mean=%.0f max=%d) keep(mean=%.0f max=%d) render(mean=%.0f max=%d)",
            generated_arr.mean(), int(generated_arr.max()),
            budget_keep_arr.mean() if budget_keep_arr is not None else 0.0,
            int(budget_keep_arr.max()) if budget_keep_arr is not None else 0,
            gauss_arr.mean(), int(gauss_arr.max()),
        )

    if budgeted_gauss_counts:
        budgeted_arr = np.asarray(budgeted_gauss_counts, dtype=np.int64)
        out["val/budgeted_gaussian_count_mean"] = float(budgeted_arr.mean())
        out["val/budgeted_gaussian_count_p95"] = float(np.percentile(budgeted_arr, 95))
        out["val/budgeted_gaussian_count_max"] = float(budgeted_arr.max())

    if dyn_gauss_counts:
        dyn_arr = np.asarray(dyn_gauss_counts, dtype=np.int64)
        out["val/dyn_gaussian_count_mean"] = float(dyn_arr.mean())
        out["val/dyn_gaussian_ratio"] = float(dyn_arr.sum()) / max(float(gauss_arr.sum()), 1.0)
        logger.info("Dynamic: mean=%.0f ratio=%.3f%%", dyn_arr.mean(), 100.0 * out["val/dyn_gaussian_ratio"])

    for t_idx in sorted(per_t_stats):
        st = per_t_stats[t_idx]
        obs = float(np.mean(st["obs_vis_ratio"])) if st["obs_vis_ratio"] else 0.0
        prop = float(np.mean(st["propagated_support_ratio"])) if st["propagated_support_ratio"] else 0.0
        conf = float(np.mean(st["prior_conf_mean"])) if st["prior_conf_mean"] else 0.0
        gs_rgb = float(np.mean(st["gs_rgb_mean"])) if st["gs_rgb_mean"] else 0.0
        pred_rgb = float(np.mean(st["pred_rgb_mean"])) if st["pred_rgb_mean"] else 0.0
        logger.info(
            "t=%d: obs_vis=%.2f%% prop_sup=%.2f%% conf=%.4f gs_rgb=%.4f pred_rgb=%.4f",
            t_idx, 100.0 * obs, 100.0 * prop, conf, gs_rgb, pred_rgb,
        )
        out[f"val/t{t_idx}_obs_vis_ratio"] = obs
        out[f"val/t{t_idx}_propagated_support_ratio"] = prop
        out[f"val/t{t_idx}_prior_conf_mean"] = conf
        out[f"val/t{t_idx}_gs_rgb_mean"] = gs_rgb
        out[f"val/t{t_idx}_pred_rgb_mean"] = pred_rgb

    logger.info("\n%s", metrics.summary_table())
    return out
