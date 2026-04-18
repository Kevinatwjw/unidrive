"""Top-level composite loss manager for GS_Scene."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
from torch import Tensor

from .angular_normal_loss import AngularL1NormalLoss
from .bundle import LossBundle
from .geometric_loss import GeometricConsistencyLoss
from .probabilistic_occ_loss import SemanticQuotaLoss
from .regularization_loss import (
    FlatSurfaceRegularizationLoss,
    GeometryPriorLoss,
    OpacityStabilizationLoss,
    SkyOpacityStabilizationLoss,
)
from .rgb_loss import RGBReconstructionLoss
from .semantic_loss import SemanticConsistencyLoss
from .warp_loss import DepthWarpPhotometricLoss


RAMP_ATTRS: tuple[str, ...] = (
    "enable_lpips",
    "enable_anchor_rgb",
    "rgb_l1_ratio",
    "rgb_ssim_ratio",
    "rgb_lpips_ratio",
    "rgb_luma_ratio",
    "rgb_chroma_ratio",
    "rgb_anchor_ratio",
    "opacity_stabilization_ratio",
    "sky_rgb_ratio",
    "sky_opacity_ratio",
    "render_depth_sparse_ratio",
    "render_normal_dense_ratio",
    "render_semantic_2d_ratio",
    "struct_semantic_aux_ratio",
    "struct_flat_surface_ratio",
    "prob_sem_ratio",
    "quota_ratio",
    "struct_count_floor_ratio",
    "quota_active_tau",
    "quota_temperature",
    "semantic_aux_3d_query_scope",
    "rgb_pass_start_epoch",
)


@dataclass
class LossConfig:
    struct_semantic_aux_ratio: float = 0.25
    struct_shape_ratio: float = 1.0
    struct_flat_surface_ratio: float = 1.0

    prob_occ_ratio: float = 1.0
    prob_sem_ratio: float = 0.75
    quota_ratio: float = 0.18
    quota_active_tau: float = 0.25
    quota_temperature: float = 0.08
    struct_count_floor_ratio: float = 0.18
    rgb_pass_start_epoch: int = 0

    scale_upper_soft_ratio: float = 0.02
    ground_plane_flatten_ratio: float = 0.05
    anisotropy_extreme_ratio: float = 0.01

    rgb_l1_ratio: float = 1.0
    rgb_ssim_ratio: float = 0.2
    rgb_lpips_ratio: float = 0.03
    rgb_luma_ratio: float = 0.0
    rgb_chroma_ratio: float = 0.06
    rgb_anchor_ratio: float = 0.25
    opacity_stabilization_ratio: float = 0.0
    sky_rgb_ratio: float = 0.0
    sky_opacity_ratio: float = 0.0
    alpha_floor: float = 0.35
    render_depth_sparse_ratio: float = 0.28
    render_normal_dense_ratio: float = 0.22
    render_semantic_2d_ratio: float = 0.08

    temporal_dynamic_ratio: float = 0.03
    temporal_dyn_aux_ratio: float = 0.15
    temporal_warp_ratio: float = 0.04
    temporal_scene_flow_ratio: float = 0.02
    temporal_lifespan_ratio: float = 0.005

    enable_lpips: bool = False
    enable_anchor_rgb: bool = True
    ignore_sky_in_rgb: bool = True
    ignore_outside_occ_in_rgb: bool = True
    use_occ_coverable_mask: bool = True

    semantic_focal_alpha: float = 0.25
    semantic_focal_gamma: float = 2.0
    semantic_lambda_dynamic: float = 2.0
    semantic_aux_3d_query_scope: str = "active_only"
    semantic_aux_3d_fallback_policy: str = "query_occ_then_uniform"
    semantic_use_lovasz: bool = True

    geometric_min_depth: float = 0.1
    geometric_max_depth: float = 80.0
    normal_angular_weight: float = 1.0
    normal_l1_weight: float = 0.5

    warp_ssim_weight: float = 0.85
    warp_auto_mask: bool = True
    warp_height: int = 448
    warp_width: int = 784

    scale_max_threshold: float = 0.28
    ground_z_target: float = 0.035
    anisotropy_max_ratio: float = 12.0
    flat_up_align_ratio: float = 0.05
    flat_vertical_extent_ratio: float = 0.05

    max_queries: int = 24
    num_classes: int = 20
    ignore_index: int = 0


class Occ2GaussianCriterion(nn.Module):
    """Composite struct/render/temporal loss helper."""

    def __init__(self, config: Optional[LossConfig] = None) -> None:
        super().__init__()
        self.config = config or LossConfig()

        self.rgb_loss = RGBReconstructionLoss(
            lambda_l1=self.config.rgb_l1_ratio,
            lambda_ssim=self.config.rgb_ssim_ratio,
            lambda_lpips=self.config.rgb_lpips_ratio,
            lambda_luma=self.config.rgb_luma_ratio,
            lambda_chroma=self.config.rgb_chroma_ratio,
            lambda_anchor=self.config.rgb_anchor_ratio,
        )
        self.semantic_loss = SemanticConsistencyLoss(
            num_classes=self.config.num_classes,
            focal_alpha=self.config.semantic_focal_alpha,
            focal_gamma=self.config.semantic_focal_gamma,
            lambda_dynamic=self.config.semantic_lambda_dynamic,
            lambda_aux=1.0,
            ignore_index=self.config.ignore_index,
            use_lovasz=self.config.semantic_use_lovasz,
        )
        self.geometric_loss = GeometricConsistencyLoss(
            lambda_dense=0.0,
            lambda_normal=0.0,
            min_depth=self.config.geometric_min_depth,
            max_depth=self.config.geometric_max_depth,
        )
        self.angular_normal_loss = AngularL1NormalLoss(
            w_angular=self.config.normal_angular_weight,
            w_l1=self.config.normal_l1_weight,
            min_depth=self.config.geometric_min_depth,
            max_depth=self.config.geometric_max_depth,
        )
        self.warp_loss = DepthWarpPhotometricLoss(
            height=self.config.warp_height,
            width=self.config.warp_width,
            ssim_weight=self.config.warp_ssim_weight,
            auto_mask=self.config.warp_auto_mask,
        )
        self.geometry_prior_loss = GeometryPriorLoss(
            scale_upper_soft_weight=self.config.scale_upper_soft_ratio,
            ground_plane_flatten_weight=self.config.ground_plane_flatten_ratio,
            anisotropy_extreme_weight=self.config.anisotropy_extreme_ratio,
            scale_max_threshold=self.config.scale_max_threshold,
            ground_z_target=self.config.ground_z_target,
            anisotropy_max_ratio=self.config.anisotropy_max_ratio,
        )
        self.opacity_stabilization_loss = OpacityStabilizationLoss(
            alpha_floor=self.config.alpha_floor,
        )
        self.sky_opacity_stabilization_loss = SkyOpacityStabilizationLoss()
        self.flat_surface_loss = FlatSurfaceRegularizationLoss(
            up_align_weight=self.config.flat_up_align_ratio,
            vertical_extent_weight=self.config.flat_vertical_extent_ratio,
        )
        self.prob_occ_loss = SemanticQuotaLoss(
            occ_weight=self.config.prob_occ_ratio,
            sem_weight=self.config.prob_sem_ratio,
            quota_weight=self.config.struct_count_floor_ratio,
            ignore_index=self.config.ignore_index,
            tau_active=self.config.quota_active_tau,
            temperature=self.config.quota_temperature,
        )

    @staticmethod
    def _reference_tensor(pred_dict: Dict[str, Tensor]) -> Tensor:
        return next(iter(pred_dict.values()))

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
                fallback_policy=self.config.semantic_aux_3d_fallback_policy,
            )
            raw_items["semantic_aux"] = loss_semantic_aux
            weights["semantic_aux"] = self.config.struct_semantic_aux_ratio
            diagnostics.update(aux_logs)

        if pred_struct.get("scales") is not None:
            reg_losses = self.geometry_prior_loss(
                scales=pred_struct["scales"],
                sem_ids=batch_struct.get("voxel_label"),
            )
            raw_items["shape"] = reg_losses["loss_reg"]
            weights["shape"] = self.config.struct_shape_ratio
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
            weights["flat_surface"] = self.config.struct_flat_surface_ratio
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
                soft_count_keep=pred_struct.get("soft_count_keep"),
                soft_count_floor=pred_struct.get("soft_count_floor"),
            )
            raw_items["prob"] = prob_losses["loss_prob_total"]
            weights["prob"] = 1.0
            diagnostics["occ"] = prob_losses["loss_prob_occ"]
            diagnostics["sem3d"] = prob_losses["loss_prob_sem"]
            diagnostics["budget_count"] = prob_losses["loss_quota"]
            for key, value in prob_losses.items():
                if key.startswith("quota/"):
                    diagnostics[key] = value

        return LossBundle.from_items(
            name="struct",
            raw_items=raw_items,
            weights=weights,
            diagnostics=diagnostics,
            reference=ref_tensor,
        )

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
                anchor_mask=batch_render.get("anchor_rgb_mask"),
                use_lpips=self.config.enable_lpips,
                use_anchor=self.config.enable_anchor_rgb,
            ).merge("rgb")
            bundle = bundle.combine(rgb_bundle)
            bundle.diagnostics["rgb_fidelity"] = rgb_bundle.total

        raw_items: dict[str, Tensor] = {}
        weights: dict[str, float] = {}
        diagnostics: dict[str, Tensor] = {}

        if (
            "semantic" in pred_render
            and "gt_semantic" in batch_render
            and self.config.render_semantic_2d_ratio > 0
        ):
            semantic_losses = self.semantic_loss(
                pred_logits=pred_render["semantic"],
                gt_labels=batch_render["gt_semantic"],
                dynamic_mask=batch_render.get("dynamic_mask"),
            )
            raw_items["semantic_2d"] = semantic_losses["loss_semantic"]
            weights["semantic_2d"] = self.config.render_semantic_2d_ratio

        if (
            "depth" in pred_render
            and "lidar_depth" in batch_render
            and self.config.render_depth_sparse_ratio > 0
        ):
            geometric_losses = self.geometric_loss(
                render_depth=pred_render["depth"],
                lidar_depth=batch_render["lidar_depth"],
                dav3_depth=None,
                intrinsics=batch_render.get("intrinsics"),
                mask=batch_render.get("rgb_supervision_mask"),
            )
            raw_items["depth_sparse"] = geometric_losses["loss_sparse"]
            weights["depth_sparse"] = self.config.render_depth_sparse_ratio

        if (
            "render_normal" in pred_render
            and "dense_normal" in batch_render
            and self.config.render_normal_dense_ratio > 0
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
            weights["normal_dense"] = self.config.render_normal_dense_ratio
            diagnostics.update(normal_log)

        if (
            "opacity" in pred_render
            and "visible_query_mask" in batch_render
            and "struct_active_mask" in batch_render
            and self.config.opacity_stabilization_ratio > 0
        ):
            alpha_reg = self.opacity_stabilization_loss(
                opacity=pred_render["opacity"],
                visible_mask=batch_render["visible_query_mask"],
                active_mask=batch_render["struct_active_mask"],
            )
            raw_items["opacity_stabilization"] = alpha_reg["loss_reg"]
            weights["opacity_stabilization"] = self.config.opacity_stabilization_ratio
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
            and self.config.sky_rgb_ratio > 0
        ):
            sky_mask = batch_render["sky_mask"].float()
            if sky_mask.dim() == 3:
                sky_mask = sky_mask.unsqueeze(1)
            sky_mask_rgb = sky_mask.expand_as(pred_render["sky_rgb"])
            sky_rgb_loss = (
                torch.abs(pred_render["sky_rgb"] - batch_render["gt_rgb"]).float() * sky_mask_rgb
            ).sum() / sky_mask_rgb.sum().clamp(min=1.0)
            raw_items["sky_rgb"] = sky_rgb_loss
            weights["sky_rgb"] = self.config.sky_rgb_ratio
            diagnostics["sky/rgb_loss"] = sky_rgb_loss

        if (
            "sky_alpha" in pred_render
            and "sky_mask" in batch_render
            and self.config.sky_opacity_ratio > 0
        ):
            sky_reg = self.sky_opacity_stabilization_loss(
                sky_alpha=pred_render["sky_alpha"],
                sky_mask=batch_render["sky_mask"],
            )
            raw_items["sky_opacity"] = sky_reg["loss_reg"]
            weights["sky_opacity"] = self.config.sky_opacity_ratio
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

    def compute_temporal_losses(
        self,
        pred_temporal: Dict[str, Tensor],
        batch_temporal: Optional[Dict[str, Any]] = None,
    ) -> LossBundle:
        reference = self._reference_tensor(pred_temporal)
        diagnostics: dict[str, Tensor] = {}
        if batch_temporal:
            diagnostics.update(
                {key: value for key, value in batch_temporal.items() if isinstance(value, Tensor)}
            )
        weights = {
            "dynamic": self.config.temporal_dynamic_ratio,
            "dyn_aux": self.config.temporal_dyn_aux_ratio,
            "warp": self.config.temporal_warp_ratio,
            "scene_flow": self.config.temporal_scene_flow_ratio,
            "lifespan": self.config.temporal_lifespan_ratio,
        }
        return LossBundle.from_items(
            name="temporal",
            raw_items=pred_temporal,
            weights=weights,
            diagnostics=diagnostics,
            reference=reference,
        )

    def apply_ramp_config(self, ramp_cfg: Dict[str, Any]) -> None:
        for attr in RAMP_ATTRS:
            if attr not in ramp_cfg or ramp_cfg[attr] is None:
                continue
            setattr(self.config, attr, ramp_cfg[attr])
        if "quota_ratio" in ramp_cfg and "struct_count_floor_ratio" not in ramp_cfg:
            self.config.struct_count_floor_ratio = ramp_cfg["quota_ratio"]
        self.rgb_loss.lambda_l1 = float(self.config.rgb_l1_ratio)
        self.rgb_loss.lambda_ssim = float(self.config.rgb_ssim_ratio)
        self.rgb_loss.lambda_lpips = float(self.config.rgb_lpips_ratio)
        self.rgb_loss.lambda_luma = float(self.config.rgb_luma_ratio)
        self.rgb_loss.lambda_chroma = float(self.config.rgb_chroma_ratio)
        self.rgb_loss.lambda_anchor = float(self.config.rgb_anchor_ratio)
        self.opacity_stabilization_loss.alpha_floor = float(self.config.alpha_floor)
        self.prob_occ_loss.sem_weight = float(self.config.prob_sem_ratio)
        self.prob_occ_loss.quota_weight = float(self.config.struct_count_floor_ratio)
        self.prob_occ_loss.tau_active = float(self.config.quota_active_tau)
        self.prob_occ_loss.temperature = float(self.config.quota_temperature)


def build_criterion(
    config: Optional[LossConfig] = None,
    **kwargs: Any,
) -> Occ2GaussianCriterion:
    if config is None:
        config = LossConfig()
    for key, value in kwargs.items():
        if hasattr(config, key):
            setattr(config, key, value)
    return Occ2GaussianCriterion(config)
