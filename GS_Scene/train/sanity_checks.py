"""训练期 runtime sanity checks（轻量、零参数、只做断言）。

本模块集中存放对关键张量形状、数值范围、语义约束的防呆校验，
供 loops / scene_assembly / 模型 forward 在 debug 模式下调用。

约定：
    * 所有函数均在 `_SANITY_ENABLED = True` 时抛出 `RuntimeError`，
      在关闭时直接 return 以保证 release 零开销。
    * 不修改输入、不引入梯度图。
    * 错误信息须包含:"哪个张量 / 期望 / 实际 / 上游模块"。
"""

from __future__ import annotations

import os
from typing import Mapping

import torch
from torch import Tensor

_SANITY_ENABLED: bool = os.environ.get("UNISCENE_SANITY", "1") != "0"


def _enabled() -> bool:
    return _SANITY_ENABLED


def check_dyn_prob(dyn_prob: Tensor, *, source: str) -> None:
    """校验 `dyn_prob` 形状 `(N, 1)` 或 `(N,)`，数值在 [0, 1]。"""
    if not _enabled():
        return
    if not isinstance(dyn_prob, Tensor):
        raise TypeError(f"[{source}] dyn_prob must be Tensor, got {type(dyn_prob)}")
    if dyn_prob.ndim not in (1, 2):
        raise RuntimeError(
            f"[{source}] dyn_prob expects ndim in (1, 2), got {dyn_prob.ndim}"
        )
    if dyn_prob.numel() == 0:
        return
    lo = float(dyn_prob.detach().min().item())
    hi = float(dyn_prob.detach().max().item())
    if lo < -1e-4 or hi > 1.0 + 1e-4:
        raise RuntimeError(
            f"[{source}] dyn_prob out of range [0, 1]: min={lo:.4f}, max={hi:.4f}"
        )


def check_dyn_partition(
    static_mask: Tensor,
    dynamic_mask: Tensor,
    *,
    source: str,
) -> None:
    """校验双阈值分区结果为硬互斥且覆盖全部样本。"""
    if not _enabled():
        return
    if static_mask.shape != dynamic_mask.shape:
        raise RuntimeError(
            f"[{source}] static/dynamic mask shape mismatch: "
            f"{tuple(static_mask.shape)} vs {tuple(dynamic_mask.shape)}"
        )
    overlap = (static_mask & dynamic_mask).any().item()
    if overlap:
        raise RuntimeError(
            f"[{source}] dynamic/static partition is not mutually exclusive"
        )
    full = (static_mask | dynamic_mask).all().item()
    if not full:
        raise RuntimeError(
            f"[{source}] dynamic/static partition does not cover all samples"
        )


def check_keep_count_v(
    keep_count_v: Tensor,
    *,
    K: int,
    source: str,
) -> None:
    """校验每体素保留数 `keep_count_v` 取值在 `[0, K]` 且为整数类型。"""
    if not _enabled():
        return
    if keep_count_v.dtype not in (torch.int32, torch.int64):
        raise RuntimeError(
            f"[{source}] keep_count_v must be int tensor, got dtype={keep_count_v.dtype}"
        )
    if keep_count_v.numel() == 0:
        return
    lo = int(keep_count_v.min().item())
    hi = int(keep_count_v.max().item())
    if lo < 0 or hi > K:
        raise RuntimeError(
            f"[{source}] keep_count_v out of range [0, {K}]: min={lo}, max={hi}"
        )


def check_sh_shapes(
    sh_dc: Tensor,
    sh_rest: Tensor,
    *,
    sh_degree: int,
    source: str,
) -> None:
    """球谐系数形状约束：`sh_dc=(..., 1, 3)`、`sh_rest=(..., K_rest, 3)`。

    `K_rest = (sh_degree+1)^2 - 1`。`sh_degree=0` 时允许 `sh_rest=None/空`。
    """
    if not _enabled():
        return
    expected_rest = (sh_degree + 1) ** 2 - 1
    if sh_dc.shape[-1] != 3 or sh_dc.shape[-2] != 1:
        raise RuntimeError(
            f"[{source}] sh_dc expects shape (..., 1, 3), got {tuple(sh_dc.shape)}"
        )
    if expected_rest == 0:
        return
    if sh_rest is None or sh_rest.numel() == 0:
        raise RuntimeError(
            f"[{source}] sh_rest missing while sh_degree={sh_degree}"
        )
    if sh_rest.shape[-1] != 3 or sh_rest.shape[-2] != expected_rest:
        raise RuntimeError(
            f"[{source}] sh_rest expects shape (..., {expected_rest}, 3), "
            f"got {tuple(sh_rest.shape)}"
        )


def check_scene_parts(scene: Mapping[str, Tensor], *, required: tuple[str, ...]) -> None:
    """场景字典必填字段校验。"""
    if not _enabled():
        return
    missing = [k for k in required if k not in scene]
    if missing:
        raise RuntimeError(f"scene dict missing required keys: {missing}")
    n = scene[required[0]].shape[0]
    for k in required:
        if scene[k].shape[0] != n:
            raise RuntimeError(
                f"scene key '{k}' row count mismatch: {scene[k].shape[0]} vs {n}"
            )


__all__ = [
    "check_dyn_prob",
    "check_dyn_partition",
    "check_keep_count_v",
    "check_sh_shapes",
    "check_scene_parts",
]
