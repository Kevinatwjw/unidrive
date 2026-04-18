"""命令行参数解析与配置。

只暴露执行类参数（运行控制、状态恢复、硬件、路径覆盖、调试开关）。
实验定义类参数（模型架构、损失系数、超参数）统一由 YAML 配置文件管理。
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from config import AppConfig, load_config, normalize_amp_dtype


def _assign_nested_override(tree: dict[str, Any], dotted_key: str, value: Any) -> None:
    parts = [part.strip() for part in dotted_key.split(".") if part.strip()]
    if not parts:
        raise ValueError(f"Invalid override key: {dotted_key!r}")
    cursor = tree
    for part in parts[:-1]:
        child = cursor.get(part)
        if child is None:
            child = {}
            cursor[part] = child
        elif not isinstance(child, dict):
            raise ValueError(
                f"Cannot assign nested override {dotted_key!r}: "
                f"segment {part!r} already maps to a non-dict value."
            )
        cursor = child
    cursor[parts[-1]] = value


def _parse_set_overrides(entries: list[str] | None) -> dict[str, Any]:
    if not entries:
        return {}
    try:
        import yaml
    except ImportError as exc:
        raise ImportError("CLI --set overrides require PyYAML (pip install pyyaml)") from exc

    overrides: dict[str, Any] = {}
    for entry in entries:
        if "=" not in entry:
            raise ValueError(
                f"Invalid --set entry {entry!r}. Expected the form section.key=value."
            )
        key, raw_value = entry.split("=", 1)
        value = yaml.safe_load(raw_value)
        _assign_nested_override(overrides, key.strip(), value)
    return overrides


def parse_args() -> AppConfig:
    """解析配置，返回 AppConfig。

    YAML 为实验定义的唯一来源；CLI 仅用于覆盖执行环境相关参数。

    用法示例::

        python train.py --config configs/base.yaml --override configs/train_gs_scene.yaml
        python train.py --config configs/base.yaml --override configs/exp_lidar_only.yaml
        python train.py --config configs/base.yaml --override configs/train_gs_scene.yaml --batch_size 2 --no_run_val
    """
    p = argparse.ArgumentParser(
        description="OCC→GS Training",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ── 核心（必须） ──────────────────────────────────────────────────────────
    p.add_argument("--config", type=str, required=True,
                   help="主 YAML 配置文件路径")
    p.add_argument("--override", type=str, default=None,
                   help="可选覆盖 YAML（消融实验差异配置）")
    p.add_argument(
        "--set",
        dest="set_overrides",
        action="append",
        default=None,
        metavar="SECTION.KEY=VALUE",
        help="通用配置覆盖，如 --set trainer.epochs=20 --set dataset.Tframe=4",
    )

    # ── 状态恢复 ──────────────────────────────────────────────────────────────
    p.add_argument("--resume", type=str, default=None,
                   help="从指定 checkpoint 路径恢复训练")
    p.add_argument("--reset_color_head", action="store_true", default=False,
                   help="恢复时重置颜色头权重")

    # ── 硬件与显存 ────────────────────────────────────────────────────────────
    p.add_argument("--batch_size", type=int, default=None,
                   help="批大小（覆盖 YAML，用于不同显存的机器）")
    p.add_argument("--num_workers", type=int, default=None,
                   help="DataLoader worker 数量")
    p.add_argument("--grad_accum", type=int, default=None,
                   help="梯度累积步数")
    p.add_argument("--amp_dtype", type=str, default=None, choices=["off", "bf16", "fp16", "fp32"],
                   help="自动混合精度数据类型")
    p.add_argument("--use_checkpoint", action="store_true", default=False,
                   help="启用 gradient checkpointing 节省显存")

    # ── 路径覆盖（跨服务器） ───────────────────────────────────────────────────
    p.add_argument("--data_root", type=str, default=None,
                   help="数据根目录（覆盖 YAML，用于不同服务器路径）")
    p.add_argument("--save_dir", type=str, default=None,
                   help="模型保存目录")
    p.add_argument("--result_dir", type=str, default=None,
                   help="结果输出目录")

    # ── 调试开关（快速命令行关闭以加速 debug） ────────────────────────────────
    p.add_argument("--run_val", dest="run_val", action="store_true", default=None,
                   help="启用验证")
    p.add_argument("--no_run_val", dest="run_val", action="store_false",
                   help="禁用验证（加速 debug）")
    p.add_argument("--export_vis", dest="export_vis", action="store_true", default=None,
                   help="导出可视化结果")
    p.add_argument("--no_export_vis", dest="export_vis", action="store_false",
                   help="跳过可视化导出")
    p.add_argument("--export_ply", dest="export_ply", action="store_true", default=None,
                   help="导出 PLY 点云")
    p.add_argument("--no_export_ply", dest="export_ply", action="store_false",
                   help="跳过 PLY 导出")
    p.add_argument("--export_gif", dest="export_gif", action="store_true", default=None,
                   help="导出 GIF 动画")
    p.add_argument("--no_export_gif", dest="export_gif", action="store_false",
                   help="跳过 GIF 导出")
    p.add_argument("--val_split", type=str, default=None, choices=["val", "train"],
                   help="验证集划分：val=验证集，train=临时用训练集")
    p.add_argument("--log_grad_norms", action="store_true", default=False,
                   help="启用 group-wise 梯度范数日志（写入 TensorBoard，默认关闭）")

    args = p.parse_args()

    # ── 加载 YAML 配置 ────────────────────────────────────────────────────────
    cli_overrides = _parse_set_overrides(args.set_overrides)
    config = load_config(args.config, override_path=args.override, cli_overrides=cli_overrides)

    # ── 应用 CLI 覆盖（仅当明确传入时才覆盖 YAML） ───────────────────────────
    t = config.trainer
    m = config.model

    if args.resume is not None:
        t.resume = args.resume
    if args.reset_color_head:
        t.reset_color_head = True
    if args.batch_size is not None:
        t.batch_size = args.batch_size
    if args.num_workers is not None:
        t.num_workers = args.num_workers
    if args.grad_accum is not None:
        t.grad_accum = args.grad_accum
    if args.amp_dtype is not None:
        t.amp_dtype = normalize_amp_dtype(args.amp_dtype)
    if args.use_checkpoint:
        m.use_checkpoint = True
    if args.data_root is not None:
        config.dataset.data_root = args.data_root
    if args.save_dir is not None:
        t.save_dir = args.save_dir
    if args.result_dir is not None:
        t.result_dir = args.result_dir
    if args.run_val is not None:
        t.run_val = args.run_val
    if args.export_vis is not None:
        t.export_vis = args.export_vis
    if args.export_ply is not None:
        t.export_ply = args.export_ply
    if args.export_gif is not None:
        t.export_gif = args.export_gif
    if args.val_split is not None:
        t.val_split = args.val_split
    if args.log_grad_norms:
        t.log_grad_norms = True
    t.amp_dtype = normalize_amp_dtype(t.amp_dtype)

    # ── 校验 ──────────────────────────────────────────────────────────────────
    if not t.save_full and not t.save_modular:
        raise ValueError("save_full 和 save_modular 不能同时为 False。")
    for key in ("data_root", "train_info_pkl", "val_info_pkl", "voxel_root"):
        if not getattr(config.dataset, key, ""):
            raise ValueError(f"缺少必要配置项：dataset.{key}")

    return config


def resolve_layout_root(layout_root: str | None, split: str) -> str | None:
    """Resolve BEV layout root for a specific split."""
    if layout_root is None:
        return None
    base = Path(layout_root)
    if base.name in {"train", "val"}:
        return str(base)
    candidate_split = base / split
    candidate_2hz_split = base / "2hz_200_200_16" / split
    if candidate_split.is_dir():
        return str(candidate_split)
    if candidate_2hz_split.is_dir():
        return str(candidate_2hz_split)
    return str(base)
