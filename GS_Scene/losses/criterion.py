"""Top-level composite loss manager for GS_Scene.

Unified naming convention: ``{domain}_{component}``, where domain is one of
``struct``, ``render``, ``temporal``.  Every weight field in ``LossConfig``
is auto-rampable via ``apply_ramp_config`` — no manual ``RAMP_ATTRS`` list.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
from torch import Tensor

from .bundle import LossBundle
from .geometric_loss import (
    AngularL1NormalLoss,
    DepthWarpPhotometricLoss,
    GeometricConsistencyLoss,
)
from .rgb_loss import RGBReconstructionLoss
from .semantic_loss import SemanticConsistencyLoss
from .structural_loss import (
    DynSupervisionLoss,
    FlatSurfaceRegularizationLoss,
    GeometryPriorLoss,
    OpacityStabilizationLoss,
    SemanticQuotaLoss,
    SkyOpacityStabilizationLoss,
)


# ── LossConfig ──────────────────────────────────────────────────────────
# Only weight coefficients, boolean toggles, and a few rampable thresholds.
# Sub-module internal hyper-params are hardcoded in each sub-module's __init__.

@dataclass
class LossConfig:
    # -- Struct loss weights --
    struct_semantic_aux: float = 0.25
    struct_shape: float = 1.0
    struct_flat_surface: float = 1.0
    struct_prob_occ: float = 1.0
    struct_prob_sem: float = 0.75
    struct_quota: float = 0.18

    # -- Render loss weights --
    render_rgb_l1: float = 1.0
    render_rgb_ssim: float = 0.2
    render_rgb_lpips: float = 0.03
    render_opacity_stab: float = 0.0
    render_sky_rgb: float = 0.0
    render_sky_opacity: float = 0.0
    render_depth_sparse: float = 0.28
    render_normal_dense: float = 0.22
    render_semantic_2d: float = 0.08

    # -- Temporal loss weights --
    temporal_dynamic: float = 0.03
    temporal_dyn_aux: float = 0.15
    temporal_dyn_sup: float = 0.5
    temporal_warp: float = 0.04
    temporal_scene_flow: float = 0.02
    temporal_lifespan: float = 0.005

    # -- Count predictor --
    count_sparse: float = 0.0
    count_target: float = 0.0
    count_keep_ratio_target: float = 0.3
    count_warmup_epochs: int = 0

    # -- Toggles --
    enable_lpips: bool = False
    ignore_sky_in_rgb: bool = True
    ignore_outside_occ_in_rgb: bool = True
    use_occ_coverable_mask: bool = True

    # -- Rampable thresholds --
    alpha_floor: float = 0.35
    rgb_pass_start_epoch: int = 0
    quota_active_tau: float = 0.25
    quota_temperature: float = 0.08
    semantic_aux_3d_query_scope: str = "active_only"


def ramp_attr_names() -> frozenset[str]:
    """All ``LossConfig`` field names eligible for phase-ramp override."""
    return frozenset(
        f.name for f in fields(LossConfig)
        if isinstance(f.default, (float, int, bool, str))
    )


# ── Occ2GaussianCriterion ──────────────────────────────────────────────

class Occ2GaussianCriterion(nn.Module):
    """Composite struct / render / temporal loss orchestrator."""

    def __init__(
        self,
        config: LossConfig | None = None,
        *,
        num_classes: int = 20,
        warp_hw: tuple[int, int] = (448, 784),
    ) -> None:
        super().__init__()
        self.config = config or LossConfig()

        self.rgb_loss = RGBReconstructionLoss(
            lambda_l1=self.config.render_rgb_l1,
            lambda_ssim=self.config.render_rgb_ssim,
            lambda_lpips=self.config.render_rgb_lpips,
        )
        self.semantic_loss = SemanticConsistencyLoss(num_classes=num_classes)
        self.geometric_loss = GeometricConsistencyLoss()
        self.angular_normal_loss = AngularL1NormalLoss()
        self.warp_loss = DepthWarpPhotometricLoss(
            height=warp_hw[0],
            width=warp_hw[1],
        )
        self.geometry_prior_loss = GeometryPriorLoss()
        self.opacity_stabilization_loss = OpacityStabilizationLoss(
            alpha_floor=self.config.alpha_floor,
        )
        self.sky_opacity_stabilization_loss = SkyOpacityStabilizationLoss()
        self.flat_surface_loss = FlatSurfaceRegularizationLoss()
        self.prob_occ_loss = SemanticQuotaLoss(
            occ_weight=self.config.struct_prob_occ,
            sem_weight=self.config.struct_prob_sem,
            quota_weight=self.config.struct_quota,
            tau_active=self.config.quota_active_tau,
            temperature=self.config.quota_temperature,
        )
        self.dyn_supervision_loss = DynSupervisionLoss()

    # ── helpers ──────────────────────────────────────────────────────

    @staticmethod
    def _reference_tensor(pred_dict: Dict[str, Tensor]) -> Tensor:
        return next(iter(pred_dict.values()))

    # ── struct losses ────────────────────────────────────────────────

    def compute_struct_losses(
        self,
        pred_struct: Dict[str, Tensor],
        batch_struct: Dict[str, Any],
    ) -> LossBundle:
        ref_tensor = self._reference_tensor(pred_struct)
        raw_items: dict[str, Tensor] = {}
        weights: dict[str, float] = {}
        diagnostics: dict[str, Tensor] = {}

        if "voxel_feat" in pred_struct and "voxel_label" in batch_struct:
            loss_semantic_aux, aux_logs = self.semantic_loss.compute_3d_aux(
                pred_struct["voxel_feat"],
                batch_struct["voxel_label"],
                query_keep=pred_struct.get("query_keep"),
                query_occ=pred_struct.get("query_occ"),
                query_priority=pred_struct.get("importance"),
                query_scope=self.config.semantic_aux_3d_query_scope,
                fallback_policy="query_occ_then_uniform",
            )
            raw_items["semantic_aux"] = loss_semantic_aux
            weights["semantic_aux"] = self.config.struct_semantic_aux
            diagnostics.update(aux_logs)

        if pred_struct.get("scales") is not None:
            reg_losses = self.geometry_prior_loss(
                scales=pred_struct["scales"],
                sem_ids=batch_struct.get("voxel_label"),
            )
            raw_items["shape"] = reg_losses["loss_reg"]
            weights["shape"] = self.config.struct_shape
            diagnostics["shape_raw"] = reg_losses["loss_reg"]
            for key, value in reg_losses.items():
                if key != "loss_reg":
                    diagnostics[key] = value

        if (
            pred_struct.get("flat_up_alignment") is not None
            and pred_struct.get("flat_vertical_extent") is not None
        ):
            flat_losses = self.flat_surface_loss(
                up_alignment=pred_struct["flat_up_alignment"],
                vertical_extent=pred_struct["flat_vertical_extent"],
                sem_ids=batch_struct.get("voxel_label"),
            )
            raw_items["flat_surface"] = flat_losses["loss_reg"]
            weights["flat_surface"] = self.config.struct_flat_surface
            diagnostics["flat_surface/up_align"] = flat_losses["loss_up_align"]
            diagnostics["flat_surface/vertical_extent"] = flat_losses["loss_vertical_extent"]

        if (
            "voxel_prob" in pred_struct
            and "voxel_sem" in pred_struct
            and "voxel_label" in batch_struct
        ):
            prob_losses = self.prob_occ_loss(
                voxel_prob=pred_struct["voxel_prob"],
                voxel_sem=pred_struct["voxel_sem"],
                voxel_label=batch_struct["voxel_label"],
                importance=pred_struct.get("importance"),
                keep_ratio=pred_struct.get("keep_ratio"),
            )
            raw_items["prob"] = prob_losses["loss_prob_total"]
            weights["prob"] = 1.0
            diagnostics["occ"] = prob_losses["loss_prob_occ"]
            diagnostics["sem3d"] = prob_losses["loss_prob_sem"]
            diagnostics["budget_count"] = prob_losses["loss_quota"]
            for key, value in prob_losses.items():
                if key.startswith("quota/"):
                    diagnostics[key] = value

        count_items, count_weights, count_diag = self._compute_count_losses(pred_struct)
        raw_items.update(count_items)
        weights.update(count_weights)
        diagnostics.update(count_diag)

        return LossBundle.from_items(
            name="struct",
            raw_items=raw_items,
            weights=weights,
            diagnostics=diagnostics,
            reference=ref_tensor,
        )

    def _compute_count_losses(
        self,
        pred_struct: Dict[str, Tensor],
    ) -> tuple[dict[str, Tensor], dict[str, float], dict[str, Tensor]]:
        items: dict[str, Tensor] = {}
        weights: dict[str, float] = {}
        diag: dict[str, Tensor] = {}

        keep_ratio = pred_struct.get("keep_ratio")

        if keep_ratio is not None and keep_ratio.numel() > 0:
            mean_keep = keep_ratio.float().mean()
            diag["count/keep_ratio_mean"] = mean_keep.detach()

            if self.config.count_sparse > 0:
                items["count_sparse"] = mean_keep
                weights["count_sparse"] = float(self.config.count_sparse)

            if self.config.count_target > 0:
                target = float(self.config.count_keep_ratio_target)
                items["count_target"] = (mean_keep - target).abs()
                weights["count_target"] = float(self.config.count_target)

        return items, weights, diag

    def count_warmup_scale(self, epoch: int) -> float:
        warm = max(int(self.config.count_warmup_epochs), 0)
        if warm <= 0:
            return 1.0
        return float(min(max(epoch, 0), warm)) / float(warm)

    # ── render losses ────────────────────────────────────────────────

    def compute_render_losses(
        self,
        pred_render: Dict[str, Tensor],
        batch_render: Dict[str, Any],
    ) -> LossBundle:
        ref_tensor = self._reference_tensor(pred_render)
        bundle = LossBundle.empty(ref_tensor, name="render")

        if "rgb" in pred_render and "gt_rgb" in batch_render:
            rgb_bundle = self.rgb_loss(
                pred_rgb=pred_render["rgb"],
                gt_rgb=batch_render["gt_rgb"],
                mask=batch_render.get("rgb_supervision_mask"),
                use_lpips=self.config.enable_lpips,
            ).merge("rgb")
            bundle = bundle.combine(rgb_bundle)
            bundle.diagnostics["rgb_fidelity"] = rgb_bundle.total

        raw_items: dict[str, Tensor] = {}
        weights: dict[str, float] = {}
        diagnostics: dict[str, Tensor] = {}

        if (
            "semantic" in pred_render
            and "gt_semantic" in batch_render
            and self.config.render_semantic_2d > 0
        ):
            semantic_losses = self.semantic_loss(
                pred_logits=pred_render["semantic"],
                gt_labels=batch_render["gt_semantic"],
                dynamic_mask=batch_render.get("dynamic_mask"),
            )
            raw_items["semantic_2d"] = semantic_losses["loss_semantic"]
            weights["semantic_2d"] = self.config.render_semantic_2d

        if (
            "depth" in pred_render
            and "lidar_depth" in batch_render
            and self.config.render_depth_sparse > 0
        ):
            geometric_losses = self.geometric_loss(
                render_depth=pred_render["depth"],
                lidar_depth=batch_render["lidar_depth"],
                dav3_depth=None,
                intrinsics=batch_render.get("intrinsics"),
                mask=batch_render.get("rgb_supervision_mask"),
            )
            raw_items["depth_sparse"] = geometric_losses["loss_sparse"]
            weights["depth_sparse"] = self.config.render_depth_sparse

        if (
            "render_normal" in pred_render
            and "dense_normal" in batch_render
            and self.config.render_normal_dense > 0
        ):
            render_depth = pred_render["depth"]
            if render_depth.dim() == 3:
                render_depth = render_depth.unsqueeze(1)
            loss_normal, normal_log = self.angular_normal_loss(
                pred_normal=pred_render["render_normal"],
                gt_normal=batch_render["dense_normal"],
                render_depth=render_depth,
                valid_mask=batch_render.get("rgb_supervision_mask"),
            )
            raw_items["normal_dense"] = loss_normal
            weights["normal_dense"] = self.config.render_normal_dense
            diagnostics.update(normal_log)

        if (
            "opacity" in pred_render
            and "visible_query_mask" in batch_render
            and "struct_active_mask" in batch_render
            and self.config.render_opacity_stab > 0
        ):
            alpha_reg = self.opacity_stabilization_loss(
                opacity=pred_render["opacity"],
                visible_mask=batch_render["visible_query_mask"],
                active_mask=batch_render["struct_active_mask"],
            )
            raw_items["opacity_stabilization"] = alpha_reg["loss_reg"]
            weights["opacity_stabilization"] = self.config.render_opacity_stab
            diagnostics["opacity_active_mean"] = alpha_reg["opacity_active_mean"]
            diagnostics["opacity_below_floor_ratio"] = alpha_reg["opacity_below_floor_ratio"]

        if "scene_alpha" in pred_render:
            diagnostics["render/scene_alpha_mean"] = pred_render["scene_alpha"].float().mean()
            if "sky_mask" in batch_render:
                sky_mask = batch_render["sky_mask"].float()
                if sky_mask.dim() == 3:
                    sky_mask = sky_mask.unsqueeze(1)
                denom = sky_mask.sum().clamp(min=1.0)
                diagnostics["render/scene_alpha_sky_mean"] = (
                    pred_render["scene_alpha"].float() * sky_mask
                ).sum() / denom

        if (
            "sky_rgb" in pred_render
            and "gt_rgb" in batch_render
            and "sky_mask" in batch_render
            and self.config.render_sky_rgb > 0
        ):
            sky_mask = batch_render["sky_mask"].float()
            if sky_mask.dim() == 3:
                sky_mask = sky_mask.unsqueeze(1)
            sky_mask_rgb = sky_mask.expand_as(pred_render["sky_rgb"])
            sky_rgb_loss = (
                torch.abs(pred_render["sky_rgb"] - batch_render["gt_rgb"]).float()
                * sky_mask_rgb
            ).sum() / sky_mask_rgb.sum().clamp(min=1.0)
            raw_items["sky_rgb"] = sky_rgb_loss
            weights["sky_rgb"] = self.config.render_sky_rgb
            diagnostics["sky/rgb_loss"] = sky_rgb_loss

        if (
            "sky_alpha" in pred_render
            and "sky_mask" in batch_render
            and self.config.render_sky_opacity > 0
        ):
            sky_reg = self.sky_opacity_stabilization_loss(
                sky_alpha=pred_render["sky_alpha"],
                sky_mask=batch_render["sky_mask"],
            )
            raw_items["sky_opacity"] = sky_reg["loss_reg"]
            weights["sky_opacity"] = self.config.render_sky_opacity
            diagnostics["sky/alpha_mean"] = sky_reg["sky_alpha_mean"]
            diagnostics["sky/opacity_stabilization"] = sky_reg["loss_reg"]

        component_bundle = LossBundle.from_items(
            raw_items=raw_items,
            weights=weights,
            diagnostics=diagnostics,
            reference=ref_tensor,
        )
        bundle = bundle.combine(component_bundle)
        return bundle.with_name("render")

    # ── temporal losses ──────────────────────────────────────────────

    def compute_temporal_losses(
        self,
        pred_temporal: Dict[str, Tensor],
        batch_temporal: Dict[str, Any] | None = None,
    ) -> LossBundle:
        reference = self._reference_tensor(pred_temporal)
        diagnostics: dict[str, Tensor] = {}
        if batch_temporal:
            diagnostics.update(
                {key: value for key, value in batch_temporal.items() if isinstance(value, Tensor)}
            )
        weights = {
            "dynamic": self.config.temporal_dynamic,
            "dyn_aux": self.config.temporal_dyn_aux,
            "dyn_sup": self.config.temporal_dyn_sup,
            "warp": self.config.temporal_warp,
            "scene_flow": self.config.temporal_scene_flow,
            "lifespan": self.config.temporal_lifespan,
        }
        return LossBundle.from_items(
            name="temporal",
            raw_items=pred_temporal,
            weights=weights,
            diagnostics=diagnostics,
            reference=reference,
        )

    # ── ramp config ──────────────────────────────────────────────────

    def apply_ramp_config(self, ramp_cfg: Dict[str, Any]) -> None:
        """Apply phase-ramp overrides to ``LossConfig`` fields.

        Any key in *ramp_cfg* that matches a ``LossConfig`` attribute is
        applied; unknown keys are silently skipped.
        """
        for key, value in ramp_cfg.items():
            if value is not None and hasattr(self.config, key):
                setattr(self.config, key, value)
        self._sync_submodules()

    def _sync_submodules(self) -> None:
        """Push current LossConfig weights into sub-module attributes."""
        cfg = self.config
        self.rgb_loss.lambda_l1 = float(cfg.render_rgb_l1)
        self.rgb_loss.lambda_ssim = float(cfg.render_rgb_ssim)
        self.rgb_loss.lambda_lpips = float(cfg.render_rgb_lpips)
        self.opacity_stabilization_loss.alpha_floor = float(cfg.alpha_floor)
        self.prob_occ_loss.occ_weight = float(cfg.struct_prob_occ)
        self.prob_occ_loss.sem_weight = float(cfg.struct_prob_sem)
        self.prob_occ_loss.quota_weight = float(cfg.struct_quota)
        self.prob_occ_loss.tau_active = float(cfg.quota_active_tau)
        self.prob_occ_loss.temperature = float(cfg.quota_temperature)


# ── Factory ──────────────────────────────────────────────────────────────

def build_criterion(
    config: LossConfig | None = None,
    *,
    num_classes: int = 20,
    warp_hw: tuple[int, int] = (448, 784),
    **kwargs: Any,
) -> Occ2GaussianCriterion:
    if config is None:
        config = LossConfig()
    for key, value in kwargs.items():
        if hasattr(config, key):
            setattr(config, key, value)
    return Occ2GaussianCriterion(config, num_classes=num_classes, warp_hw=warp_hw)
