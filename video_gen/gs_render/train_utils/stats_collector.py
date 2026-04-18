"""收集训练统计信息（valid_ratio、opacity 统计等）。"""
from __future__ import annotations

from typing import Dict, Optional

import torch


def collect_step_stats(
    outputs: Dict,
    batch: Dict,
    aligned_outputs: Optional[Dict] = None,
    device: torch.device = None,
) -> Dict[str, float]:
    """
    收集训练步骤的统计信息。
    
    Args:
        outputs: 模型输出字典（包含 render_images, render_depths, render_alphas 等）
        batch: 输入 batch
        aligned_outputs: 对齐后的点云输出（可选）
        device: 设备
        
    Returns:
        统计信息字典（键名以 stat/ 开头）
    """
    stats = {}
    
    # =========================================================
    # 1. Render Alpha 统计（判断画面是否"消失"）
    # =========================================================
    if "render_alphas" in outputs:
        render_alphas = outputs["render_alphas"]  # [T, V, 1, H, W] 或 [B, T, V, 1, H, W]
        stats["stat/render_alpha_mean"] = float(render_alphas.mean().item())
        stats["stat/render_alpha_max"] = float(render_alphas.max().item())
    
    # =========================================================
    # 2. Opacity 统计（判断点云不透明度）
    # =========================================================
    if aligned_outputs is not None:
        opacity = aligned_outputs.get("opacity")  # [T, max_N, 1]
        valid_points_mask = aligned_outputs.get("valid_points_mask")  # [T, max_N]
        
        if opacity is not None:
            # 所有点的统计
            stats["stat/opacity_mean_all"] = float(opacity.mean().item())
            stats["stat/opacity_max_all"] = float(opacity.max().item())
            
            # 有效点的统计
            if valid_points_mask is not None:
                valid_opacity = opacity[valid_points_mask]
                if valid_opacity.numel() > 0:
                    stats["stat/opacity_mean_valid"] = float(valid_opacity.mean().item())
                    stats["stat/opacity_max_valid"] = float(valid_opacity.max().item())
    
    # =========================================================
    # 3. 有效点比例（判断 mask 是否正常）
    # =========================================================
    if aligned_outputs is not None:
        valid_points_count = aligned_outputs.get("valid_points_count")  # [T]
        max_N = aligned_outputs.get("max_N", None)
        if max_N is None:
            xyz = aligned_outputs.get("xyz", None)
            if torch.is_tensor(xyz) and xyz.dim() >= 2:
                max_N = int(xyz.shape[1])

        if torch.is_tensor(max_N):
            max_N_val = int(max_N.item())
        else:
            max_N_val = int(max_N) if max_N is not None else 0

        # 从 aligned_outputs 获取 T（更准确，因为 aligned_outputs 是单个样本的）
        # aligned_outputs 的形状是 [T, max_N, ...]，所以 T = aligned_outputs 的第一个维度
        if torch.is_tensor(valid_points_count):
            T = int(valid_points_count.shape[0])
        elif isinstance(valid_points_count, (list, tuple)):
            T = len(valid_points_count)
        else:
            # Fallback: 从 batch 获取（但 batch 是整个 batch，可能不准确）
            T = batch.get("semantic", torch.empty(0)).shape[1] if "semantic" in batch else 1

        if valid_points_count is not None and max_N_val > 0:
            # 总有效点数
            valid_sum = valid_points_count.sum().item()
            stats["stat/num_points_valid_count_sum"] = float(valid_sum)

            # 有效点比例
            total_possible = T * max_N_val
            if total_possible > 0:
                valid_ratio = valid_sum / total_possible
                stats["stat/valid_ratio"] = float(valid_ratio)
    
    # =========================================================
    # 4. 点云数量统计（已有，但统一收集）
    # =========================================================
    if aligned_outputs is not None:
        num_points_padded = aligned_outputs.get("num_points_padded")
        if torch.is_tensor(num_points_padded):
            stats["stat/num_points_padded"] = float(num_points_padded.item())
        elif num_points_padded is not None:
            stats["stat/num_points_padded"] = float(num_points_padded)
        else:
            xyz = aligned_outputs.get("xyz", None)
            if torch.is_tensor(xyz) and xyz.dim() >= 2:
                stats["stat/num_points_padded"] = float(xyz.shape[1])
    
    return stats
