"""Strongly typed configuration for GS_Scene."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from losses import LossConfig as CriterionLossConfig

_AMP_DTYPE_ALIASES: Dict[str, str] = {
    "fp32": "off",
    "float32": "off",
    "none": "off",
}


def normalize_amp_dtype(value: str | None) -> str:
    if value is None:
        return "bf16"
    norm = str(value).strip().lower()
    norm = _AMP_DTYPE_ALIASES.get(norm, norm)
    if norm not in {"off", "fp16", "bf16"}:
        raise ValueError(
            f"Unsupported amp_dtype={value!r}. Expected one of: off, fp16, bf16, fp32."
        )
    return norm


@dataclass
class ModelConfig:
    dim: int = 128
    num_queries: int = 24
    query_selection_mode: str = "budget_st"
    use_checkpoint: bool = False
    sparse_backend: str = "spconv"
    sparse_use_unet: bool = True
    attn_backend: str = "flash"
    enable_rgb: bool = True
    rgb_embed_dim: int = 1024
    rgb_depth: int = 12
    rgb_num_heads: int = 16
    rgb_patch_embed: str = "dinov2_vitl14_reg"
    rgb_freeze_backbone: bool = True
    rgb_freeze_attention: bool = True
    rgb_pretrained_path: Optional[str] = None
    vggt_ckpt_path: Optional[str] = None
    rgb_dense_decoder: bool = False
    rgb_dense_decoder_mode: str = "train_val"
    rgb_dense_hidden_dim: int = 256
    rgb_dpt_fusion: bool = False
    rgb_dpt_out_channels: list[int] = field(default_factory=lambda: [256, 512, 1024, 1024])
    rgb_intermediate_layer_idx: list[int] = field(default_factory=lambda: [4, 11, 17, 23])
    dyn_aux_every_n: int = 5
    color_chunk_n: int = 128
    enable_semantic_quota: bool = True
    quota_warmup_floor_ratio: float = 0.70
    opacity_init_bias: float = -0.3
    initial_hard_scale_max: float = 0.28
    base_query_ratio: float = 0.25
    rgb_backprop_ratio: float = 0.0
    prop_delta_max: float = 1.25
    prop_support_floor: float = 0.0
    prop_support_scale: float = 1.0
    proj_footprint_weight: float = 1.0
    view_coverage_weight: float = 1.0
    expected_depth_weight: float = 1.0
    flat_scale_cap_near: float = 0.04
    flat_scale_cap_far: float = 0.08
    enable_sky: bool = True
    sky_resolution: int = 96
    sky_radius: float = 80.0
    num_classes: int = 20
    attn_fallback: str = "sdpa_math"
    attn_force_fp32: bool = True


@dataclass
class StructRecipeConfig:
    semantic_aux_ratio: float = 0.25
    prob_occ_ratio: float = 1.0
    prob_sem_ratio: float = 0.75
    quota_active_tau: float = 0.25
    quota_temperature: float = 0.08
    struct_count_floor_ratio: float = 0.18
    rgb_pass_start_epoch: int = 0
    shape_ratio: float = 1.0
    flat_surface_ratio: float = 1.0
    scale_upper_soft_ratio: float = 0.02
    ground_plane_flatten_ratio: float = 0.05
    anisotropy_extreme_ratio: float = 0.01


@dataclass
class RenderRecipeConfig:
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
    sparse_depth_ratio: float = 0.28
    dense_normal_ratio: float = 0.22
    semantic_2d_ratio: float = 0.08


@dataclass
class TemporalRecipeConfig:
    dynamic_ratio: float = 0.03
    dyn_aux_ratio: float = 0.15
    warp_ratio: float = 0.04
    scene_flow_ratio: float = 0.02
    lifespan_ratio: float = 0.005


@dataclass
class MaskingConfig:
    ignore_sky_in_rgb: bool = True
    ignore_outside_occ_in_rgb: bool = True
    use_occ_coverable_mask: bool = True


@dataclass
class LossConfigDict:
    struct_recipe: StructRecipeConfig = field(default_factory=StructRecipeConfig)
    render_recipe: RenderRecipeConfig = field(default_factory=RenderRecipeConfig)
    temporal_recipe: TemporalRecipeConfig = field(default_factory=TemporalRecipeConfig)
    masking: MaskingConfig = field(default_factory=MaskingConfig)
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
    scale_max_threshold: float = 0.28
    ground_z_target: float = 0.035
    anisotropy_max_ratio: float = 12.0
    flat_up_align_ratio: float = 0.05
    flat_vertical_extent_ratio: float = 0.05
    ignore_index: int = 0

    def to_criterion_config(
        self,
        *,
        max_queries: int,
        warp_height: int,
        warp_width: int,
    ) -> CriterionLossConfig:
        return CriterionLossConfig(
            struct_semantic_aux_ratio=self.struct_recipe.semantic_aux_ratio,
            struct_shape_ratio=self.struct_recipe.shape_ratio,
            struct_flat_surface_ratio=self.struct_recipe.flat_surface_ratio,
            prob_occ_ratio=self.struct_recipe.prob_occ_ratio,
            prob_sem_ratio=self.struct_recipe.prob_sem_ratio,
            quota_active_tau=self.struct_recipe.quota_active_tau,
            quota_temperature=self.struct_recipe.quota_temperature,
            struct_count_floor_ratio=self.struct_recipe.struct_count_floor_ratio,
            rgb_pass_start_epoch=self.struct_recipe.rgb_pass_start_epoch,
            scale_upper_soft_ratio=self.struct_recipe.scale_upper_soft_ratio,
            ground_plane_flatten_ratio=self.struct_recipe.ground_plane_flatten_ratio,
            anisotropy_extreme_ratio=self.struct_recipe.anisotropy_extreme_ratio,
            rgb_l1_ratio=self.render_recipe.rgb_l1_ratio,
            rgb_ssim_ratio=self.render_recipe.rgb_ssim_ratio,
            rgb_lpips_ratio=self.render_recipe.rgb_lpips_ratio,
            rgb_luma_ratio=self.render_recipe.rgb_luma_ratio,
            rgb_chroma_ratio=self.render_recipe.rgb_chroma_ratio,
            rgb_anchor_ratio=self.render_recipe.rgb_anchor_ratio,
            opacity_stabilization_ratio=self.render_recipe.opacity_stabilization_ratio,
            sky_rgb_ratio=self.render_recipe.sky_rgb_ratio,
            sky_opacity_ratio=self.render_recipe.sky_opacity_ratio,
            alpha_floor=self.render_recipe.alpha_floor,
            render_depth_sparse_ratio=self.render_recipe.sparse_depth_ratio,
            render_normal_dense_ratio=self.render_recipe.dense_normal_ratio,
            render_semantic_2d_ratio=self.render_recipe.semantic_2d_ratio,
            temporal_dynamic_ratio=self.temporal_recipe.dynamic_ratio,
            temporal_dyn_aux_ratio=self.temporal_recipe.dyn_aux_ratio,
            temporal_warp_ratio=self.temporal_recipe.warp_ratio,
            temporal_scene_flow_ratio=self.temporal_recipe.scene_flow_ratio,
            temporal_lifespan_ratio=self.temporal_recipe.lifespan_ratio,
            ignore_sky_in_rgb=self.masking.ignore_sky_in_rgb,
            ignore_outside_occ_in_rgb=self.masking.ignore_outside_occ_in_rgb,
            use_occ_coverable_mask=self.masking.use_occ_coverable_mask,
            semantic_focal_alpha=self.semantic_focal_alpha,
            semantic_focal_gamma=self.semantic_focal_gamma,
            semantic_lambda_dynamic=self.semantic_lambda_dynamic,
            semantic_aux_3d_query_scope=self.semantic_aux_3d_query_scope,
            semantic_aux_3d_fallback_policy=self.semantic_aux_3d_fallback_policy,
            semantic_use_lovasz=self.semantic_use_lovasz,
            geometric_min_depth=self.geometric_min_depth,
            geometric_max_depth=self.geometric_max_depth,
            normal_angular_weight=self.normal_angular_weight,
            normal_l1_weight=self.normal_l1_weight,
            warp_ssim_weight=self.warp_ssim_weight,
            warp_auto_mask=self.warp_auto_mask,
            warp_height=warp_height,
            warp_width=warp_width,
            scale_max_threshold=self.scale_max_threshold,
            ground_z_target=self.ground_z_target,
            anisotropy_max_ratio=self.anisotropy_max_ratio,
            flat_up_align_ratio=self.flat_up_align_ratio,
            flat_vertical_extent_ratio=self.flat_vertical_extent_ratio,
            max_queries=max_queries,
            num_classes=20,
            ignore_index=self.ignore_index,
        )


@dataclass
class DatasetConfig:
    data_root: str = ""
    train_info_pkl: str = ""
    val_info_pkl: str = ""
    voxel_root: str = ""
    layout_root: Optional[str] = None
    semantic_mask_root: Optional[str] = None
    lidar_depth_root: Optional[str] = None
    dense_normal_root: Optional[str] = None
    dynamic_mask_source: str = "hybrid_intersection"
    dynamic_vel_thresh: float = 0.3
    Tframe: int = 1
    sample_stride: int = 1
    resize_h: int = 448
    resize_w: int = 784

    @property
    def resize(self) -> tuple[int, int]:
        return (self.resize_h, self.resize_w)


@dataclass
class TrainerConfig:
    batch_size: int = 4
    num_workers: int = 4
    epochs: int = 100
    lr: float = 4e-5
    weight_decay: float = 1e-4
    warmup_iters: int = 500
    grad_accum: int = 1
    num_views_per_iter: int = 3
    grad_clip: float = 1.0
    save_dir: str = ""
    save_every: int = 5
    log_every: int = 10
    resume: Optional[str] = None
    result_dir: str = ""
    tb_logdir: str = ""
    save_full: bool = True
    save_modular: bool = True
    reset_color_head: bool = False
    run_val: bool = True
    val_split: str = "val"
    val_every: int = 1
    val_num_views: int = 3
    val_max_batches: int = 0
    export_vis: bool = True
    export_ply: bool = True
    export_gif: bool = True
    export_mp4: bool = False
    export_compact_vis: bool = True
    export_video_format: str = "gif"
    ply_color_mode: str = "auto"
    sequence_fps: int = 2
    vis_anchor_batch: int = 0
    vis_anchor_b: int = 0
    vis_anchor_t: int = 0
    vis_anchor_view: int = 0
    temporal_dynamic_max_points: int = 1024
    render_max_distance: float = 90.0
    render_max_gaussians: int = 1200000
    sem_noise_rate: float = 0.0
    struct_weight: float = 1.0
    render_weight: float = 1.0
    temporal_weight: float = 0.0
    phase_scheduler: bool = False
    phase_transition_epochs: str = ""
    phase_plateau_metric: str = "val/miou_3d"
    phase_plateau_patience: int = 5
    phase_ramp_steps: int = 300
    phases: Optional[List[Dict[str, Any]]] = None
    log_grad_norms: bool = False
    amp_dtype: str = "bf16"


@dataclass
class AppConfig:
    model: ModelConfig
    loss: LossConfigDict
    dataset: DatasetConfig
    trainer: TrainerConfig
    seed: int = 42

    @property
    def loss_criterion(self) -> CriterionLossConfig:
        return self.loss.to_criterion_config(
            max_queries=self.model.num_queries,
            warp_height=self.dataset.resize_h,
            warp_width=self.dataset.resize_w,
        )


def _merge_dicts(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge_dicts(merged[key], value)
        else:
            merged[key] = value
    return merged


def _flatten_to_nested(flat: Dict[str, Any]) -> Dict[str, Any]:
    model_keys = {
        "dim", "num_queries", "query_selection_mode", "use_checkpoint", "sparse_backend",
        "sparse_use_unet", "attn_backend", "enable_rgb", "rgb_embed_dim", "rgb_depth",
        "rgb_num_heads", "rgb_patch_embed", "rgb_freeze_backbone", "rgb_freeze_attention",
        "rgb_pretrained_path", "vggt_ckpt_path", "rgb_dense_decoder", "rgb_dense_decoder_mode",
        "rgb_dense_hidden_dim", "rgb_dpt_fusion", "rgb_dpt_out_channels",
        "rgb_intermediate_layer_idx", "dyn_aux_every_n", "color_chunk_n",
        "enable_semantic_quota", "quota_warmup_floor_ratio", "opacity_init_bias",
        "initial_hard_scale_max", "base_query_ratio", "prop_delta_max",
        "prop_support_floor", "prop_support_scale", "proj_footprint_weight",
        "view_coverage_weight", "expected_depth_weight", "flat_scale_cap_near",
        "flat_scale_cap_far",
    }
    dataset_keys = {
        "data_root", "train_info_pkl", "val_info_pkl", "voxel_root", "layout_root",
        "semantic_mask_root", "lidar_depth_root", "dense_normal_root", "dynamic_mask_source",
        "dynamic_vel_thresh", "Tframe", "sample_stride", "resize_h", "resize_w",
    }
    trainer_keys = {
        "batch_size", "num_workers", "epochs", "lr", "weight_decay", "warmup_iters",
        "grad_accum", "num_views_per_iter", "grad_clip", "save_dir", "save_every",
        "log_every", "resume", "result_dir", "tb_logdir", "save_full",
        "save_modular", "reset_color_head", "run_val", "val_split", "val_every",
        "val_num_views", "val_max_batches", "export_vis", "export_ply", "export_gif",
        "export_mp4", "export_compact_vis", "export_video_format", "ply_color_mode",
        "sequence_fps", "vis_anchor_batch", "vis_anchor_b", "vis_anchor_t", "vis_anchor_view",
        "temporal_dynamic_max_points", "render_max_distance", "render_max_gaussians",
        "sem_noise_rate", "struct_weight", "render_weight", "temporal_weight",
        "phase_scheduler", "phase_transition_epochs", "phase_plateau_metric",
        "phase_plateau_patience", "phase_ramp_steps", "phases", "log_grad_norms",
        "amp_dtype",
    }
    loss_root_keys = {
        "semantic_focal_alpha", "semantic_focal_gamma", "semantic_lambda_dynamic",
        "semantic_aux_3d_query_scope", "semantic_aux_3d_fallback_policy",
        "semantic_use_lovasz", "geometric_min_depth", "geometric_max_depth",
        "normal_angular_weight", "normal_l1_weight", "warp_ssim_weight", "warp_auto_mask",
        "scale_max_threshold", "ground_z_target", "anisotropy_max_ratio",
        "flat_up_align_ratio", "flat_vertical_extent_ratio", "ignore_index",
    }
    nested: Dict[str, Any] = {
        "model": {},
        "loss": {
            "struct_recipe": {},
            "render_recipe": {},
            "temporal_recipe": {},
            "masking": {},
        },
        "dataset": {},
        "trainer": {},
    }
    for key, value in flat.items():
        if key in model_keys:
            nested["model"][key] = value
        elif key in dataset_keys:
            nested["dataset"][key] = value
        elif key in trainer_keys:
            nested["trainer"][key] = value
        elif key in loss_root_keys:
            nested["loss"][key] = value
        elif key == "phases":
            nested["trainer"]["phases"] = value
    return nested


def _build_app_config(data: Dict[str, Any], scene_root: Path) -> AppConfig:
    model_cfg = ModelConfig(**data.get("model", {}))
    loss_data = dict(data.get("loss", {}))
    loss_cfg = LossConfigDict(
        struct_recipe=StructRecipeConfig(**loss_data.pop("struct_recipe", {})),
        render_recipe=RenderRecipeConfig(**loss_data.pop("render_recipe", {})),
        temporal_recipe=TemporalRecipeConfig(**loss_data.pop("temporal_recipe", {})),
        masking=MaskingConfig(**loss_data.pop("masking", {})),
        **loss_data,
    )
    dataset_cfg = DatasetConfig(**data.get("dataset", {}))
    trainer_defaults = {
        "save_dir": str(scene_root.parent / "ckpt" / "GS_scene"),
        "result_dir": str(scene_root.parent / "data" / "results" / "GS_scene"),
        "tb_logdir": str(scene_root / "log" / "tb"),
    }
    trainer_data = dict(trainer_defaults)
    trainer_data.update(data.get("trainer", {}))
    if "phases" in data and "phases" not in trainer_data:
        trainer_data["phases"] = data["phases"]
    trainer_cfg = TrainerConfig(**trainer_data)
    trainer_cfg.amp_dtype = normalize_amp_dtype(trainer_cfg.amp_dtype)
    return AppConfig(
        model=model_cfg,
        loss=loss_cfg,
        dataset=dataset_cfg,
        trainer=trainer_cfg,
        seed=int(data.get("seed", 42)),
    )


def app_config_from_flat_dict(flat: Dict[str, Any], scene_root: Optional[Path] = None) -> AppConfig:
    nested = _flatten_to_nested(flat)
    base_root = scene_root or Path.cwd()
    return _build_app_config(nested, base_root)


def load_config(
    config_path: str,
    override_path: Optional[str] = None,
    cli_overrides: Optional[Dict[str, Any]] = None,
) -> AppConfig:
    try:
        import yaml
    except ImportError as exc:
        raise ImportError("Config loading requires PyYAML (pip install pyyaml)") from exc

    with open(config_path, "r", encoding="utf-8") as file:
        base = yaml.safe_load(file) or {}
    if not isinstance(base, dict):
        raise ValueError(f"Config must be a dict: {config_path}")

    merged = base
    if override_path:
        with open(override_path, "r", encoding="utf-8") as file:
            override = yaml.safe_load(file) or {}
        if not isinstance(override, dict):
            raise ValueError(f"Override config must be a dict: {override_path}")
        merged = _merge_dicts(merged, override)
    if cli_overrides:
        merged = _merge_dicts(merged, cli_overrides)
    if "model" not in merged:
        merged = _flatten_to_nested(merged)

    scene_root = Path(config_path).resolve().parents[1]
    return _build_app_config(merged, scene_root)
