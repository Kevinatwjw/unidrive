"""Standardized log formatting for training and validation.

Provides fixed-width training log lines and tabulated validation metrics.
"""

from __future__ import annotations

from typing import Any


def format_train_line(
    epoch: int,
    total_epochs: int,
    batch: int,
    total_batches: int,
    log_dict: dict[str, Any],
    lr: float,
    iter_time: float,
) -> str:
    """Format a single training step into a fixed-width log line.

    Example output:
    [E01/100][B032/500] total=0.4523 | struct=0.1234 render=0.2891 temporal=0.0398 | gauss(gen=48000 keep=12000 ratio=25.0%) | lr=1.00e-4 it=0.342s
    """
    total = _get_scalar(log_dict, "loss/total", 0.0)
    struct = _get_scalar(log_dict, "loss/struct_total", 0.0)
    render = _get_scalar(log_dict, "loss/render_total", 0.0)
    temporal = _get_scalar(log_dict, "loss/temporal_total", 0.0)

    gen_count = _get_scalar(log_dict, "struct/generated_gaussian_count", 0.0)
    keep_count = _get_scalar(log_dict, "struct/budget_keep_gaussian_count", 0.0)
    keep_ratio = _get_scalar(log_dict, "struct/budget_keep_ratio_actual", 0.0)

    parts = [
        f"[E{epoch + 1:02d}/{total_epochs}][B{batch + 1:03d}/{total_batches}]",
        f"total={total:.4f}",
        "|",
        f"struct={struct:.4f} render={render:.4f} temporal={temporal:.4f}",
        "|",
        f"gauss(gen={int(gen_count)} keep={int(keep_count)} ratio={100 * keep_ratio:.1f}%)",
        "|",
        f"lr={lr:.2e} it={iter_time:.3f}s",
    ]
    return " ".join(parts)


def format_val_table(metrics: dict[str, float]) -> str:
    """Format validation metrics as a compact table.

    Example:
    ┌──────────┬──────────┬──────────┬──────────┐
    │  PSNR    │  SSIM    │  LPIPS   │  mIoU3D  │
    ├──────────┼──────────┼──────────┼──────────┤
    │  22.34   │  0.7821  │  0.1234  │  0.4567  │
    └──────────┴──────────┴──────────┴──────────┘
    """
    columns = [
        ("PSNR", "nvs/psnr", "{:.2f}"),
        ("SSIM", "nvs/ssim", "{:.4f}"),
        ("LPIPS", "nvs/lpips", "{:.4f}"),
        ("mIoU3D", "sem3d/miou", "{:.4f}"),
        ("mIoU2D", "sem2d/miou", "{:.4f}"),
        ("AbsRel", "depth/abs_rel", "{:.4f}"),
        ("MedAngErr", "normal/median_angle_err", "{:.2f}"),
    ]

    available = [(name, key, fmt) for name, key, fmt in columns if key in metrics]
    if not available:
        return "(no validation metrics available)"

    col_w = 10

    def _cell(text: str) -> str:
        return f" {text:^{col_w - 2}} "

    sep_h = "─" * col_w
    top = "┌" + "┬".join(sep_h for _ in available) + "┐"
    mid = "├" + "┼".join(sep_h for _ in available) + "┤"
    bot = "└" + "┴".join(sep_h for _ in available) + "┘"
    header = "│" + "│".join(_cell(name) for name, _, _ in available) + "│"
    values = "│" + "│".join(_cell(fmt.format(metrics[key])) for _, key, fmt in available) + "│"

    return "\n".join([top, header, mid, values, bot])


def format_gauss_summary(metrics: dict[str, float]) -> str:
    """One-line Gaussian count summary from validation metrics."""
    parts = []
    for prefix, label in (
        ("val/generated_gaussian_count", "gen"),
        ("val/budget_keep_gaussian_count", "keep"),
        ("val/gaussian_count", "render"),
    ):
        mean = metrics.get(f"{prefix}_mean")
        max_val = metrics.get(f"{prefix}_max")
        if mean is not None:
            parts.append(f"{label}(mean={int(mean)} max={int(max_val or 0)})")
    return " | ".join(parts) if parts else ""


def _get_scalar(d: dict[str, Any], key: str, default: float = 0.0) -> float:
    v = d.get(key, default)
    if hasattr(v, "item"):
        return float(v.item())
    return float(v)
