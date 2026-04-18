"""Shared loss bundle helpers for GS_Scene."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

from torch import Tensor

_PASSTHROUGH_PREFIXES: tuple[str, ...] = (
    "loss/",
    "weighted/",
    "struct/",
    "render/",
    "temporal/",
    "mask/",
    "rgb/",
    "geom/",
    "sky/",
    "dyn_aux/",
)


def _resolve_reference_tensor(
    *,
    reference: Tensor | None,
    raw_items: Mapping[str, Tensor] | None,
    weighted_items: Mapping[str, Tensor] | None,
    diagnostics: Mapping[str, Tensor] | None,
) -> Tensor:
    for source in (raw_items, weighted_items, diagnostics):
        if source:
            return next(iter(source.values()))
    if reference is None:
        raise ValueError("LossBundle requires a tensor reference when no items are provided.")
    return reference


def _to_weight_tensor(reference: Tensor, weight: float | Tensor) -> Tensor:
    if isinstance(weight, Tensor):
        return weight.to(device=reference.device, dtype=reference.dtype)
    return reference.new_tensor(float(weight))


def _prefix_key(prefix: str, key: str) -> str:
    return f"{prefix}_{key}" if prefix else key


@dataclass
class LossBundle:
    total: Tensor
    raw_items: dict[str, Tensor] = field(default_factory=dict)
    weighted_items: dict[str, Tensor] = field(default_factory=dict)
    diagnostics: dict[str, Tensor] = field(default_factory=dict)
    name: str | None = None

    @classmethod
    def empty(cls, reference: Tensor, *, name: str | None = None) -> "LossBundle":
        zero = reference.new_tensor(0.0)
        return cls(
            total=zero,
            raw_items={},
            weighted_items={},
            diagnostics={},
            name=name,
        )

    @classmethod
    def from_items(
        cls,
        *,
        raw_items: Mapping[str, Tensor] | None = None,
        weights: Mapping[str, float | Tensor] | None = None,
        diagnostics: Mapping[str, Tensor] | None = None,
        name: str | None = None,
        reference: Tensor | None = None,
    ) -> "LossBundle":
        raw_items = dict(raw_items or {})
        diagnostics = dict(diagnostics or {})
        reference_tensor = _resolve_reference_tensor(
            reference=reference,
            raw_items=raw_items,
            weighted_items=None,
            diagnostics=diagnostics,
        )
        total = reference_tensor.new_tensor(0.0)
        weighted_items: dict[str, Tensor] = {}
        for key, value in raw_items.items():
            weight_value = 1.0 if weights is None else weights.get(key, 1.0)
            weighted = value * _to_weight_tensor(value, weight_value)
            weighted_items[key] = weighted
            total = total + weighted
        return cls(
            total=total,
            raw_items=raw_items,
            weighted_items=weighted_items,
            diagnostics=diagnostics,
            name=name,
        )

    def with_name(self, name: str | None) -> "LossBundle":
        return LossBundle(
            total=self.total,
            raw_items=dict(self.raw_items),
            weighted_items=dict(self.weighted_items),
            diagnostics=dict(self.diagnostics),
            name=name,
        )

    def merge(self, prefix: str, weight: float | Tensor = 1.0) -> "LossBundle":
        weight_tensor = _to_weight_tensor(self.total, weight)
        return LossBundle(
            total=self.total * weight_tensor,
            raw_items={_prefix_key(prefix, key): value for key, value in self.raw_items.items()},
            weighted_items={
                _prefix_key(prefix, key): value * weight_tensor
                for key, value in self.weighted_items.items()
            },
            diagnostics={_prefix_key(prefix, key): value for key, value in self.diagnostics.items()},
            name=self.name,
        )

    def combine(self, other: "LossBundle") -> "LossBundle":
        name = self.name if self.name is not None else other.name
        return LossBundle(
            total=self.total + other.total,
            raw_items={**self.raw_items, **other.raw_items},
            weighted_items={**self.weighted_items, **other.weighted_items},
            diagnostics={**self.diagnostics, **other.diagnostics},
            name=name,
        )

    def _log_key(self, key: str) -> str:
        if self.name is None or key.startswith(_PASSTHROUGH_PREFIXES):
            return key
        return f"{self.name}/{key}"

    def to_log_dict(self) -> dict[str, Tensor]:
        logs: dict[str, Tensor] = {}
        if self.name is not None:
            logs[f"loss/{self.name}_total"] = self.total

        for key, value in self.raw_items.items():
            logs[self._log_key(key)] = value
        for key, value in self.diagnostics.items():
            logs[self._log_key(key)] = value
        for key, value in self.weighted_items.items():
            weighted_key = key.replace("/", "_")
            if self.name is not None:
                weighted_key = f"{self.name}_{weighted_key}"
            logs[f"weighted/{weighted_key}"] = value
        return logs
