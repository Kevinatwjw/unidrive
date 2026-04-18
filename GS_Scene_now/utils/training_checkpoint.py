"""训练断点保存/恢复工具。

设计目标：
1. 完整保存恢复状态（model/optimizer/scheduler/scaler）。
2. latest checkpoint 可直接恢复，避免手工查找 epoch 文件。
3. 对 AMP 断点恢复采用严格校验，避免 silent mismatch。
4. 支持分模块保存/加载，便于增量加载或切换模型结构。

分模块设计参考:
- HuggingFace Transformers: 按 shard 保存，支持 from_pretrained 部分加载
- timm: load_state_dict_from_url + strict=False 按前缀匹配
- mmdet3d: 按 backbone / neck / head 分组保存
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

logger = logging.getLogger(__name__)


# ---- 模块分组定义 ----
# 每个 key 是逻辑分组名，value 是该组参数名的前缀列表。
# 参数匹配规则: 参数名以列表中任一前缀开头则归入该组。
DEFAULT_MODULE_GROUPS: Dict[str, List[str]] = OrderedDict(
    semantic=[
        "sem_embedding",
        "occ_sem_shortcut",
        "sem_proto_proj",
        "sem_temperature",
    ],
    sparse_encoder=[
        "sparse_encoder",
    ],
    bev_encoder=[
        "bev_encoder",
    ],
    transformer=[
        "transformer",
    ],
    heads=[
        "heads",
    ],
    gaussian_adapter=[
        "gaussian_adapter",
    ],
)


def _group_state_dict(
    state_dict: Dict[str, Any],
    module_groups: Optional[Dict[str, List[str]]] = None,
) -> Dict[str, Dict[str, Any]]:
    """将扁平 state_dict 按模块分组拆分。"""
    groups = module_groups or DEFAULT_MODULE_GROUPS
    result: Dict[str, Dict[str, Any]] = {g: {} for g in groups}
    result["_other"] = {}

    for key, val in state_dict.items():
        placed = False
        for group_name, prefixes in groups.items():
            if any(key.startswith(p) or key.startswith(f"module.{p}") for p in prefixes):
                clean_key = key[len("module."):] if key.startswith("module.") else key
                result[group_name][clean_key] = val
                placed = True
                break
        if not placed:
            result["_other"][key] = val

    return result


def save_training_checkpoint(
    save_dir: str | Path,
    epoch: int,
    global_step: int,
    model_state: dict[str, Any],
    optimizer_state: dict[str, Any],
    scheduler_state: dict[str, Any],
    scaler_state: Optional[dict[str, Any]],
    args_dict: dict[str, Any],
    phase_scheduler_state: Optional[dict[str, Any]] = None,
    save_full: bool = True,
    save_modular: bool = True,
    module_groups: Optional[Dict[str, List[str]]] = None,
) -> Path:
    """保存训练 checkpoint，并同步写入 latest.pth。

    当 save_modular=True 时，额外在 save_dir/modules/ 下按模块分组
    保存独立的 .pth 文件，便于后期单独加载特定模块。
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    if not save_full and not save_modular:
        raise ValueError("Both save_full and save_modular are False; nothing to save.")

    epoch_path = save_dir / f"epoch_{epoch + 1:04d}.pth"
    latest_path = save_dir / "latest.pth"
    if save_full:
        ckpt = {
            "epoch": epoch,
            "global_step": global_step,
            "model": model_state,
            "optimizer": optimizer_state,
            "scheduler": scheduler_state,
            "scaler": scaler_state,
            "args": args_dict,
            "phase_scheduler": phase_scheduler_state,
        }
        torch.save(ckpt, epoch_path)
        torch.save(ckpt, latest_path)

    if save_modular:
        mod_dir = save_dir / "modules" / f"epoch_{epoch + 1:04d}"
        mod_dir.mkdir(parents=True, exist_ok=True)
        grouped = _group_state_dict(model_state, module_groups)
        for group_name, group_sd in grouped.items():
            if group_sd:
                torch.save(group_sd, mod_dir / f"{group_name}.pth")
        (save_dir / "modules" / "latest").mkdir(parents=True, exist_ok=True)
        for group_name, group_sd in grouped.items():
            if group_sd:
                torch.save(group_sd, save_dir / "modules" / "latest" / f"{group_name}.pth")
        logger.info(
            "Modular checkpoint saved: %s (%s)",
            mod_dir, ", ".join(k for k, v in grouped.items() if v),
        )

    return epoch_path if save_full else (save_dir / "modules" / f"epoch_{epoch + 1:04d}")


def resolve_resume_path(resume: str | Path) -> Path:
    """解析 resume 路径。目录输入会自动映射到 latest.pth。"""
    p = Path(resume)
    if p.is_dir():
        p = p / "latest.pth"
    if not p.exists():
        raise FileNotFoundError(f"Resume checkpoint not found: {p}")
    return p


def load_training_checkpoint(
    resume: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: Optional[torch.amp.GradScaler],
    use_amp: bool,
    model_strict: bool = True,
) -> Tuple[int, int, dict[str, Any], Optional[dict[str, Any]]]:
    """恢复训练状态，返回 (start_epoch, global_step, ckpt_args, phase_scheduler_state)。"""
    resume_path = resolve_resume_path(resume)
    ckpt = torch.load(resume_path, map_location="cpu")

    if model_strict:
        try:
            load_info = model.load_state_dict(ckpt["model"], strict=True)
        except RuntimeError as exc:
            raise RuntimeError(
                "Strict checkpoint restore failed. This may be caused by any model/checkpoint "
                "schema mismatch; if you are resuming from a pre-unification dual-alpha "
                "checkpoint, those checkpoints are unsupported after alpha unification."
            ) from exc
        missing = list(getattr(load_info, "missing_keys", []))
        unexpected = list(getattr(load_info, "unexpected_keys", []))
        if missing:
            logger.warning("Checkpoint missing model keys (%d): %s", len(missing), missing[:20])
        if unexpected:
            logger.warning(
                "Checkpoint has unexpected model keys (%d): %s",
                len(unexpected), unexpected[:20],
            )
    else:
        load_report = _load_partial_state_dict(model, ckpt["model"], strict=False)
        if load_report.get("missing"):
            logger.warning(
                "Checkpoint missing model keys (%d): %s",
                len(load_report["missing"]),
                load_report["missing"][:20],
            )
        if load_report.get("unexpected"):
            logger.warning(
                "Checkpoint has unexpected model keys (%d): %s",
                len(load_report["unexpected"]),
                load_report["unexpected"][:20],
            )
        shape_mismatch = load_report.get("shape_mismatch", [])
        if shape_mismatch:
            logger.warning(
                "Checkpoint skipped shape-mismatch model keys (%d): %s",
                len(shape_mismatch),
                shape_mismatch[:20],
            )

    try:
        optimizer.load_state_dict(ckpt["optimizer"])
    except (ValueError, KeyError, RuntimeError) as exc:
        logger.warning(
            "Optimizer state mismatch (%s), skipping optimizer restore. "
            "LR and momentum will reset to initial values.",
            exc,
        )

    try:
        scheduler.load_state_dict(ckpt["scheduler"])
    except (ValueError, KeyError, RuntimeError) as exc:
        logger.warning("Scheduler state mismatch (%s), skipping scheduler restore.", exc)

    if use_amp:
        if scaler is None:
            raise ValueError("use_amp=True but GradScaler is None")
        if "scaler" not in ckpt or ckpt["scaler"] is None:
            raise KeyError(
                f"AMP training requires scaler state in checkpoint: {resume_path}"
            )
        scaler.load_state_dict(ckpt["scaler"])

    start_epoch = ckpt.get("epoch", 0) + 1
    global_step = ckpt.get("global_step", 0)
    ckpt_args = ckpt.get("args", {})
    phase_state = ckpt.get("phase_scheduler")
    return start_epoch, global_step, ckpt_args, phase_state


def load_modular_checkpoint(
    model: torch.nn.Module,
    module_source: str | Path,
    module_names: Optional[List[str]] = None,
    module_groups: Optional[Dict[str, List[str]]] = None,
    strict: bool = False,
) -> Dict[str, Any]:
    """从分模块 checkpoint 加载指定模块的权重。

    支持两种路径形式:
    1. 目录路径 (如 ckpt/modules/epoch_0010/): 从该目录下的
       {module_name}.pth 文件逐个加载。
    2. 完整 checkpoint 路径 (.pth 文件): 从中提取 model state_dict，
       按 module_groups 过滤出指定模块的 key 后加载。

    Args:
        model: 目标模型。
        module_source: 分模块目录或完整 checkpoint 路径。
        module_names: 要加载的模块名列表。None 则加载所有可用模块。
        module_groups: 模块分组定义。None 则使用 DEFAULT_MODULE_GROUPS。
        strict: 是否严格匹配（每个指定模块的全部参数必须存在）。

    Returns:
        加载结果摘要: {module_name: {"loaded": n_keys, "missing": [...], "unexpected": [...]}}
    """
    source = Path(module_source)
    groups = module_groups or DEFAULT_MODULE_GROUPS

    if module_names is None:
        module_names = list(groups.keys())
    else:
        unknown = [m for m in module_names if m not in groups]
        if unknown:
            raise ValueError(
                f"Unknown module names {unknown}. "
                f"Available modules: {list(groups.keys())}"
            )

    report: Dict[str, Any] = {}

    if source.is_dir():
        for mod_name in module_names:
            mod_path = source / f"{mod_name}.pth"
            if not mod_path.exists():
                logger.warning("Module file not found, skipping: %s", mod_path)
                report[mod_name] = {"loaded": 0, "status": "not_found"}
                continue
            mod_sd = torch.load(mod_path, map_location="cpu")
            info = _load_partial_state_dict(model, mod_sd, strict=strict)
            report[mod_name] = info
            logger.info(
                "Loaded module '%s': %d keys (missing=%d, unexpected=%d)",
                mod_name, info["loaded"],
                len(info.get("missing", [])),
                len(info.get("unexpected", [])),
            )
    elif source.is_file():
        ckpt = torch.load(str(source), map_location="cpu")
        full_sd = ckpt.get("model", ckpt)
        grouped = _group_state_dict(full_sd, groups)
        for mod_name in module_names:
            mod_sd = grouped.get(mod_name, {})
            if not mod_sd:
                logger.warning("No keys for module '%s' in checkpoint", mod_name)
                report[mod_name] = {"loaded": 0, "status": "empty"}
                continue
            info = _load_partial_state_dict(model, mod_sd, strict=strict)
            report[mod_name] = info
            logger.info(
                "Loaded module '%s' from full ckpt: %d keys (missing=%d, unexpected=%d)",
                mod_name, info["loaded"],
                len(info.get("missing", [])),
                len(info.get("unexpected", [])),
            )
    else:
        raise FileNotFoundError(f"Module source not found: {source}")

    return report


def _load_partial_state_dict(
    model: torch.nn.Module,
    partial_sd: Dict[str, Any],
    strict: bool = False,
) -> Dict[str, Any]:
    """将部分 state_dict 加载到模型，自动跳过形状不匹配的 key。"""
    model_sd = model.state_dict()
    to_load: Dict[str, Any] = {}
    unexpected: List[str] = []
    shape_mismatch: List[str] = []
    missing: List[str] = []

    for key, val in partial_sd.items():
        candidates = [key, f"module.{key}"]
        matched = None
        for c in candidates:
            if c in model_sd:
                matched = c
                break
        if matched is None:
            unexpected.append(key)
            continue

        if model_sd[matched].shape != val.shape:
            logger.warning(
                "Shape mismatch for '%s': ckpt=%s vs model=%s, skipping",
                key, val.shape, model_sd[matched].shape,
            )
            shape_mismatch.append(key)
            continue

        to_load[matched] = val

    if strict:
        for key in model_sd:
            clean = key[len("module."):] if key.startswith("module.") else key
            if clean in partial_sd and key not in to_load:
                missing.append(key)

    model.load_state_dict(to_load, strict=False)

    return {
        "loaded": len(to_load),
        "missing": missing,
        "shape_mismatch": shape_mismatch,
        "unexpected": unexpected,
    }
