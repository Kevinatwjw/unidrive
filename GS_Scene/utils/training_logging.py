"""Training logging helpers for terminal and TensorBoard."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch


def _to_float(v: Any) -> float:
    if isinstance(v, torch.Tensor):
        if v.numel() != 1:
            raise ValueError(f"Expected scalar tensor for logging, got shape {tuple(v.shape)}")
        return float(v.detach().cpu().item())
    return float(v)


def extract_scalar_log_dict(log_dict: dict[str, Any]) -> dict[str, float]:
    """Extract scalar values from a mixed log dict."""
    out: dict[str, float] = {}
    for k, v in log_dict.items():
        if isinstance(v, (int, float)):
            out[k] = float(v)
        elif isinstance(v, torch.Tensor) and v.numel() == 1:
            out[k] = _to_float(v)
    return out


def summarize_step_log(
    log_dict: dict[str, Any],
    total_loss: float,
    lr: float,
    iter_sec: float,
) -> dict[str, float]:
    """Build a concise terminal summary keyed by struct/render/temporal bundles."""
    scalars = extract_scalar_log_dict(log_dict)
    loss_struct = scalars.get("loss/struct_total", 0.0)
    loss_render = scalars.get("loss/render_total", 0.0)
    loss_temporal = scalars.get("loss/temporal_total", 0.0)
    real_total = scalars.get("loss/total", loss_struct + loss_render + loss_temporal)
    if real_total == 0.0:
        real_total = float(total_loss)
    return {
        "loss_total": real_total,
        "loss_3d": loss_struct,
        "loss_2d": loss_render + loss_temporal,
        "loss_render": loss_render,
        "loss_temporal": loss_temporal,
        "lr": lr,
        "iter_sec": iter_sec,
    }


class ScalarWriter:
    """Lightweight TensorBoard scalar writer."""

    def __init__(self, log_dir: str | Path, enabled: bool, is_main: bool) -> None:
        self.enabled = enabled and is_main
        self.writer = None
        if self.enabled:
            from torch.utils.tensorboard import SummaryWriter

            self.writer = SummaryWriter(str(log_dir))

    def add_scalars(self, global_step: int, scalars: dict[str, float]) -> None:
        if self.writer is None:
            return
        for k, v in scalars.items():
            self.writer.add_scalar(k, v, global_step)

    def close(self) -> None:
        if self.writer is not None:
            self.writer.close()
