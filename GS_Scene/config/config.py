"""Strongly typed configuration for GS_Scene.

Recipe field names match ``LossConfig`` in ``losses.criterion`` 1-to-1,
eliminating the manual mapping in ``to_criterion_config``.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field, fields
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
    sparse_use_unet: bool = True
    sparse_bottleneck_blocks: int = 3
    sparse_bottleneck_mid_c: Optional[int] = None
    enable_rgb: bool = True
    rgb_pretrained_path: Optional[str] = None
    vggt_ckpt_path: Optional[str] = None
    dyn_aux_every_n: int = 5
    dyn_head_hidden: int = 64
    enable_semantic_quota: bool = True
    quota_warmup_floor_ratio: float = 0.70
    opacity_init_bias: float = -0.3
    initial_hard_scale_max: float = 0.28
    base_query_ratio: float = 0.25
    rgb_backprop_ratio: float = 0.0
    proj_footprint_weight: float = 1.0
    view_coverage_weight: float = 1.0
    expected_depth_weight: float = 1.0
    flat_scale_cap_near: float = 0.04
    flat_scale_cap_far: float = 0.08
    enable_sky: bool = True
    sky_resolution: int = 96
    sky_radius: float = 80.0
    num_classes: int = 20
    scene_token_num: int = 16
    scene_token_compressor_layers: int = 2
    scene_cross_attn_layers: int = 1
    count_predictor_enable: bool = False
    count_predictor_hidden: int = 64
    count_predictor_delta_max: float = 0.15
    count_keep_ratio_target: float = 0.3
    count_warmup_epochs: int = 3
    dyn_tau_hi: float = 0.6
    dyn_tau_lo: float = 0.4
    static_crossframe_pool: bool = False


# ── Loss recipe configs ─────────────────────────────────────────────────
# Field names mirror CriterionLossConfig exactly — no mapping needed.

@dataclass
class StructRecipeConfig:
    struct_semantic_aux: float = 0.25
    struct_shape: float = 1.0
    struct_flat_surface: float = 1.0
    struct_prob_occ: float = 1.0
    struct_prob_sem: float = 0.75
    struct_quota: float = 0.18
    quota_active_tau: float = 0.25
    quota_temperature: float = 0.08
    rgb_pass_start_epoch: int = 0


@dataclass
class RenderRecipeConfig:
    render_rgb_l1: float = 1.0
    render_rgb_ssim: float = 0.2
    render_rgb_lpips: float = 0.03
    render_opacity_stab: float = 0.0
    render_sky_rgb: float = 0.0
    render_sky_opacity: float = 0.0
    alpha_floor: float = 0.35
    render_depth_sparse: float = 0.28
    render_normal_dense: float = 0.22
    render_semantic_2d: float = 0.08


@dataclass
class TemporalRecipeConfig:
    temporal_dynamic: float = 0.03
    temporal_dyn_aux: float = 0.15
    temporal_dyn_sup: float = 0.5
    temporal_warp: float = 0.04
    temporal_scene_flow: float = 0.02
    temporal_lifespan: float = 0.005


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
    semantic_aux_3d_query_scope: str = "active_only"
    _num_classes: int = 20

    def to_criterion_config(
        self,
        *,
        count_keep_ratio_target: float = 0.3,
        count_warmup_epochs: int = 0,
    ) -> CriterionLossConfig:
        """Build ``CriterionLossConfig`` by auto-copying matching fields."""
        cfg = CriterionLossConfig()
        for recipe in (
            self.struct_recipe,
            self.render_recipe,
            self.temporal_recipe,
            self.masking,
        ):
            for f in fields(recipe):
                if hasattr(cfg, f.name):
                    setattr(cfg, f.name, getattr(recipe, f.name))
        cfg.semantic_aux_3d_query_scope = self.semantic_aux_3d_query_scope
        cfg.count_keep_ratio_target = count_keep_ratio_target
        cfg.count_warmup_epochs = count_warmup_epochs
        return cfg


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
        self.loss._num_classes = self.model.num_classes
        return self.loss.to_criterion_config(
            count_keep_ratio_target=self.model.count_keep_ratio_target,
            count_warmup_epochs=self.model.count_warmup_epochs,
        )


def _merge_dicts(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge_dicts(merged[key], value)
        else:
            merged[key] = value
    return merged


def _dataclass_field_names(cls: type) -> set[str]:
    return {f.name for f in fields(cls) if not f.name.startswith("_")}


def _flatten_to_nested(flat: Dict[str, Any]) -> Dict[str, Any]:
    """Auto-route flat keys to nested config sections based on dataclass fields."""
    model_keys = _dataclass_field_names(ModelConfig)
    dataset_keys = _dataclass_field_names(DatasetConfig)
    trainer_keys = _dataclass_field_names(TrainerConfig)
    loss_root_keys = _dataclass_field_names(LossConfigDict) - {
        "struct_recipe", "render_recipe", "temporal_recipe", "masking",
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
    return nested


def _filter_known_fields(cls: type, data: Dict[str, Any]) -> Dict[str, Any]:
    """Keep only keys that correspond to dataclass fields."""
    known = _dataclass_field_names(cls)
    return {k: v for k, v in data.items() if k in known}


def _build_app_config(data: Dict[str, Any], scene_root: Path) -> AppConfig:
    model_cfg = ModelConfig(**_filter_known_fields(ModelConfig, data.get("model", {})))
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


def app_config_from_flat_dict(
    flat: Dict[str, Any],
    scene_root: Optional[Path] = None,
) -> AppConfig:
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
