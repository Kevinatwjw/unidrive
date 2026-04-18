"""YAML-driven phase scheduler for composite loss groups.

PhaseConfig fields use the same unified names as ``LossConfig`` in
``losses.criterion``.  ``apply_ramp_config`` accepts any key that is a
valid ``LossConfig`` attribute — no hard-coded ``RAMP_ATTRS`` needed.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Dict, List, Optional

from losses.criterion import LossConfig, ramp_attr_names

logger = logging.getLogger(__name__)

_RAMPABLE_LOSS_ATTRS: frozenset[str] = ramp_attr_names()

_NUMERIC_PHASE_ATTRS: tuple[str, ...] = (
    "struct_weight",
    "render_weight",
    "temporal_weight",
    "struct_semantic_aux",
    "struct_shape",
    "struct_flat_surface",
    "struct_prob_occ",
    "struct_prob_sem",
    "struct_quota",
    "quota_active_tau",
    "quota_temperature",
    "render_rgb_l1",
    "render_rgb_ssim",
    "render_rgb_lpips",
    "render_opacity_stab",
    "render_sky_rgb",
    "render_sky_opacity",
    "render_depth_sparse",
    "render_normal_dense",
    "render_semantic_2d",
    "temporal_dyn_sup",
    "rgb_backprop_ratio",
)

_DIRECT_PHASE_ATTRS: tuple[str, ...] = (
    "train_render_use_budget_mask",
    "train_render_budget_warmup_epochs",
    "enable_lpips",
    "semantic_aux_3d_query_scope",
    "temporal_decay_enabled",
    "val_use_budget_mask",
    "val_collect_budgeted_diagnostics",
    "rgb_pass_start_epoch",
)


@dataclass
class PhaseConfig:
    name: str
    struct_weight: Optional[float] = None
    render_weight: Optional[float] = None
    temporal_weight: Optional[float] = None
    # Loss weights (unified names matching LossConfig)
    struct_semantic_aux: Optional[float] = None
    struct_shape: Optional[float] = None
    struct_flat_surface: Optional[float] = None
    struct_prob_occ: Optional[float] = None
    struct_prob_sem: Optional[float] = None
    struct_quota: Optional[float] = None
    quota_active_tau: Optional[float] = None
    quota_temperature: Optional[float] = None
    render_rgb_l1: Optional[float] = None
    render_rgb_ssim: Optional[float] = None
    render_rgb_lpips: Optional[float] = None
    render_opacity_stab: Optional[float] = None
    render_sky_rgb: Optional[float] = None
    render_sky_opacity: Optional[float] = None
    render_depth_sparse: Optional[float] = None
    render_normal_dense: Optional[float] = None
    render_semantic_2d: Optional[float] = None
    temporal_dyn_sup: Optional[float] = None
    alpha_floor: Optional[float] = None
    semantic_aux_3d_query_scope: Optional[str] = None
    rgb_pass_start_epoch: Optional[int] = None
    # Toggles
    enable_lpips: Optional[bool] = None
    # Non-criterion fields (handled by phase scheduler / train loop)
    rgb_backprop_ratio: Optional[float] = None
    train_render_use_budget_mask: Optional[bool] = None
    train_render_budget_warmup_epochs: Optional[int] = None
    temporal_decay_enabled: Optional[bool] = None
    val_use_budget_mask: Optional[bool] = None
    val_collect_budgeted_diagnostics: Optional[bool] = None
    freeze_modules: List[str] = field(default_factory=list)
    active_groups: List[str] = field(default_factory=list)


def phases_from_yaml_list(data: Optional[List[Dict[str, Any]]]) -> List[PhaseConfig]:
    if not data or not isinstance(data, list):
        return []
    valid_attrs = (
        set(_NUMERIC_PHASE_ATTRS)
        | set(_DIRECT_PHASE_ATTRS)
        | {"freeze_modules", "active_groups", "name", "alpha_floor"}
    )
    result: List[PhaseConfig] = []
    for index, item in enumerate(data):
        if not isinstance(item, dict):
            continue
        phase_kwargs: Dict[str, Any] = {"name": item.get("name", f"phase{index}")}
        for key, value in item.items():
            if key in valid_attrs and value is not None:
                phase_kwargs[key] = (
                    list(value) if key in {"freeze_modules", "active_groups"} else value
                )
        result.append(PhaseConfig(**phase_kwargs))
    return result


def phase_from_loss_config(loss_cfg: Any) -> PhaseConfig:
    rgb_pass_start_epoch = 0
    if loss_cfg is not None and hasattr(loss_cfg, "rgb_pass_start_epoch"):
        rgb_pass_start_epoch = int(loss_cfg.rgb_pass_start_epoch)
    return PhaseConfig(
        name="default",
        struct_weight=1.0,
        render_weight=1.0,
        temporal_weight=0.0,
        train_render_use_budget_mask=True,
        train_render_budget_warmup_epochs=1,
        enable_lpips=False,
        temporal_decay_enabled=False,
        val_use_budget_mask=True,
        val_collect_budgeted_diagnostics=False,
        rgb_pass_start_epoch=rgb_pass_start_epoch,
        freeze_modules=[],
        active_groups=["struct", "render"],
    )


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * min(max(t, 0.0), 1.0)


class TrainingPhaseScheduler:
    """Interpolate phase-level group weights and runtime toggles."""

    def __init__(
        self,
        phases: Optional[List[PhaseConfig]] = None,
        transition_epochs: Optional[List[int]] = None,
        plateau_metric: str = "val/miou_3d",
        plateau_patience: int = 5,
        plateau_min_delta: float = 0.002,
        ramp_steps: int = 300,
        enabled: bool = True,
    ) -> None:
        self.phases = phases if phases else [phase_from_loss_config(None)]
        self.transition_epochs = sorted(transition_epochs or [])
        self.plateau_metric = plateau_metric
        self.plateau_patience = plateau_patience
        self.plateau_min_delta = plateau_min_delta
        self.ramp_steps = max(ramp_steps, 1)
        self.enabled = enabled

        self._current_phase = 0
        self._transition_step: Optional[int] = None
        self._best_metric = -float("inf")
        self._no_improve_count = 0
        self._freeze_applied_phase = -1

    @property
    def current_phase(self) -> int:
        return self._current_phase

    @property
    def current_phase_name(self) -> str:
        return self.phases[self._current_phase].name

    @property
    def max_phase(self) -> int:
        return len(self.phases) - 1

    def _advance_phase(self, global_step: int, epoch: int, reason: str) -> bool:
        if self._current_phase >= self.max_phase:
            return False
        old_name = self.phases[self._current_phase].name
        self._current_phase += 1
        self._transition_step = global_step
        self._no_improve_count = 0
        self._best_metric = -float("inf")
        logger.info(
            "=== Phase %d->%d: %s -> %s (epoch %d, step %d, reason: %s) ===",
            self._current_phase - 1,
            self._current_phase,
            old_name,
            self.phases[self._current_phase].name,
            epoch,
            global_step,
            reason,
        )
        return True

    def step(
        self,
        epoch: int,
        global_step: int,
        val_metrics: Optional[Dict[str, float]] = None,
    ) -> bool:
        if not self.enabled or self._current_phase >= self.max_phase:
            return False

        for phase_index, transition_epoch in enumerate(self.transition_epochs):
            if phase_index == self._current_phase and epoch >= transition_epoch:
                return self._advance_phase(global_step, epoch, f"epoch>={transition_epoch}")

        if val_metrics and self.plateau_metric in val_metrics:
            value = val_metrics[self.plateau_metric]
            if value > self._best_metric + self.plateau_min_delta:
                self._best_metric = value
                self._no_improve_count = 0
            else:
                self._no_improve_count += 1
                logger.info(
                    "Plateau: %s=%.4f, no_improve=%d/%d",
                    self.plateau_metric,
                    value,
                    self._no_improve_count,
                    self.plateau_patience,
                )
                if self._no_improve_count >= self.plateau_patience:
                    return self._advance_phase(
                        global_step, epoch, f"plateau({self.plateau_metric})"
                    )
        return False

    def _ramp_t(self, global_step: int) -> float:
        if self._transition_step is None or self._current_phase == 0:
            return 1.0
        return min((global_step - self._transition_step) / self.ramp_steps, 1.0)

    def is_ramping(self, global_step: int) -> bool:
        return self.enabled and self._ramp_t(global_step) < 1.0

    def _phase_to_dict(self, phase: PhaseConfig) -> Dict[str, Any]:
        out = asdict(phase)
        return {k: v for k, v in out.items() if v is not None}

    def get_full_config(self, global_step: int) -> Dict[str, Any]:
        if not self.enabled:
            return self._phase_to_dict(self.phases[0])
        ramp_t = self._ramp_t(global_step)
        current_phase = self.phases[self._current_phase]
        if ramp_t >= 1.0 or self._current_phase == 0:
            return self._phase_to_dict(current_phase)
        previous_phase = self.phases[self._current_phase - 1]
        return self._interpolate(previous_phase, current_phase, ramp_t)

    def _interpolate(
        self, phase_a: PhaseConfig, phase_b: PhaseConfig, ramp_t: float
    ) -> Dict[str, Any]:
        dict_a = self._phase_to_dict(phase_a)
        dict_b = self._phase_to_dict(phase_b)
        result: Dict[str, Any] = {"name": dict_b.get("name", phase_b.name)}
        for attr in _NUMERIC_PHASE_ATTRS:
            value_a = dict_a.get(attr)
            value_b = dict_b.get(attr)
            if value_a is not None and value_b is not None:
                result[attr] = _lerp(float(value_a), float(value_b), ramp_t)
            elif value_b is not None:
                result[attr] = value_b
            elif value_a is not None:
                result[attr] = value_a
        for attr in _DIRECT_PHASE_ATTRS:
            if attr in dict_b:
                result[attr] = dict_b[attr]
            elif attr in dict_a:
                result[attr] = dict_a[attr]
        result["freeze_modules"] = list(
            dict_b.get("freeze_modules", dict_a.get("freeze_modules", []))
        )
        result["active_groups"] = list(
            dict_b.get("active_groups", dict_a.get("active_groups", []))
        )
        return result

    def needs_freeze_update(self) -> bool:
        if self._current_phase != self._freeze_applied_phase:
            self._freeze_applied_phase = self._current_phase
            return True
        return False

    def state_dict(self) -> Dict[str, Any]:
        return {
            "current_phase": self._current_phase,
            "transition_step": self._transition_step,
            "best_metric": self._best_metric,
            "no_improve_count": self._no_improve_count,
            "freeze_applied_phase": self._freeze_applied_phase,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self._current_phase = state.get("current_phase", 0)
        self._transition_step = state.get("transition_step")
        self._best_metric = state.get("best_metric", -float("inf"))
        self._no_improve_count = state.get("no_improve_count", 0)
        self._freeze_applied_phase = state.get("freeze_applied_phase", -1)


def apply_full_config(
    criterion: Any,
    model: Any,
    config: Dict[str, Any],
    logger_fn: Any = None,
) -> None:
    """Apply phase config to criterion and model.

    Criterion receives all keys — ``apply_ramp_config`` silently skips
    keys that are not ``LossConfig`` attributes.
    """
    criterion.apply_ramp_config(config)

    freeze_names = config.get("freeze_modules", [])
    raw_model = model.module if hasattr(model, "module") else model
    if "rgb_backprop_ratio" in config and hasattr(raw_model, "set_rgb_backprop_ratio"):
        raw_model.set_rgb_backprop_ratio(float(config["rgb_backprop_ratio"]))
    for name, param in raw_model.named_parameters():
        should_freeze = any(name.startswith(prefix) for prefix in freeze_names)
        if param.requires_grad == (not should_freeze):
            continue
        param.requires_grad_(not should_freeze)

    if logger_fn:
        visible_cfg = {key: value for key, value in config.items() if key != "freeze_modules"}
        logger_fn("Phase config: %s freeze=%s", visible_cfg, freeze_names)
