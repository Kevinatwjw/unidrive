"""训练/验证期日志与统计工具（从 loops.py 抽出）。

对外暴露的 API 均不改变语义，仅做"单一职责"文件拆分。这些函数 *不*
直接写入 tensorboard / stdout；它们只产出 Python-dict 或字符串，由
上层 `train_step` / `validate_epoch` 决定如何落地。
"""

from __future__ import annotations

import torch
from torch import Tensor

from losses import LossBundle


def accumulate_bundle_logs(
    log_sums: dict[str, Tensor],
    *,
    bundle: LossBundle | None = None,
    extra_logs: dict[str, Tensor] | None = None,
) -> None:
    """把 ``bundle.to_log_dict()`` 与 ``extra_logs`` 累加到 ``log_sums``。

    * 只对形状 `()` / `(1,)` 的标量 Tensor 做累加；其余直接忽略。
    * 写入时 `detach` 掉梯度图，避免显存泄漏。
    """
    if bundle is not None:
        extra_logs = {**bundle.to_log_dict(), **(extra_logs or {})}
    if extra_logs is None:
        return
    for key, value in extra_logs.items():
        if isinstance(value, Tensor) and value.numel() == 1:
            log_sums[key] = log_sums.get(key, torch.zeros_like(value)) + value.detach()


def safe_tensor_mean(tensor: Tensor, mask: Tensor | None = None) -> Tensor:
    """对可能为空的张量取均值：空选择返回 0。"""
    if mask is not None:
        tensor = tensor[mask]
    if tensor.numel() == 0:
        device = mask.device if mask is not None else tensor.device
        return torch.tensor(0.0, device=device)
    return tensor.float().mean()


def tensor_stats_line(prefix: str, tensor: Tensor) -> str:
    """格式化一行诊断信息：min/mean/max + 1%/99% 分位数。"""
    data = tensor.detach().float()
    if data.numel() == 0:
        return f"{prefix}: empty"
    return (
        f"{prefix}: min={float(data.min().item()):.4f} "
        f"mean={float(data.mean().item()):.4f} "
        f"max={float(data.max().item()):.4f} | "
        f"p01={float(torch.quantile(data, 0.01).item()):.4f} "
        f"p99={float(torch.quantile(data, 0.99).item()):.4f}"
    )


def count_query_keep(query_keep: Tensor | None) -> tuple[Tensor | None, Tensor | None]:
    """统计 `query_keep > 0.5` 的实际保留数与保留率。"""
    if query_keep is None:
        return None, None
    keep_mask = query_keep > 0.5
    keep_count = keep_mask.float().sum().detach()
    keep_ratio = keep_mask.float().mean().detach()
    return keep_count, keep_ratio


def frame_budget_keep_count(frame_gs: dict[str, Tensor]) -> int:
    """Count budget-kept gaussians for one frame_gs dict."""
    query_keep = frame_gs.get("query_keep")
    if query_keep is None or query_keep.numel() == 0:
        return int(frame_gs["xyz"].shape[0]) if "xyz" in frame_gs else 0
    keep = query_keep > 0.5
    return int(keep.sum().item())


__all__ = [
    "accumulate_bundle_logs",
    "count_query_keep",
    "frame_budget_keep_count",
    "safe_tensor_mean",
    "tensor_stats_line",
]
