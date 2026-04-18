"""
基础损失类 (Base Loss Class)

本模块定义了损失计算的基类，负责：
1. 从配置中读取损失权重
2. 提供统一的日志记录接口
3. 为子类提供通用的初始化逻辑
"""
from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn as nn


class BaseLoss(nn.Module):
    """
    损失计算的基类。
    负责权重初始化和日志记录。
    """
    def __init__(self, cfg, rank):
        super().__init__()
        self.rank = rank
        
        # 从配置中读取损失权重，如果没有则使用默认值
        # 建议配置: l1=0.8, ssim=0.2, lpips=0.05, smooth=0.01
        self.lambda_l1 = cfg.get('lambda_l1', 1.0)
        self.lambda_ssim = cfg.get('lambda_ssim', 0.2)
        self.lambda_lpips = cfg.get('lambda_lpips', 0.05)
        self.lambda_smooth = cfg.get('lambda_smooth', 0.01)

    def get_logs(self, loss_dict: Dict[str, Any], output: Dict[str, Any]) -> Dict[str, Any]:
        """
        记录训练过程中的统计信息。
        
        Args:
            loss_dict: 损失字典，用于记录各项损失和统计值
            output: model_wrapper 返回的字典
        
        Returns:
            更新后的 loss_dict
        """
        # 1) Opacity 统计：优先只统计 valid points，避免把 padding 0 算进去。
        # 兼容形状：
        # - opacity: [T, max_N, 1] 或 [B, N, 1] 或 [N, 1] / [N]
        # - valid_points_mask: [T, max_N] 或 [B, N] 或 [N]
        if "opacity" in output and isinstance(output["opacity"], torch.Tensor):
            op = output["opacity"]
            loss_dict["stat/opacity_mean_all"] = float(op.float().mean().item())
            loss_dict["stat/opacity_max_all"] = float(op.float().max().item())

            vm = output.get("valid_points_mask", None)
            if isinstance(vm, torch.Tensor):
                vm = vm.to(dtype=torch.bool)
                # broadcast to opacity shape
                if op.dim() == vm.dim() + 1 and op.shape[-1] == 1:
                    vm = vm.unsqueeze(-1)
                if vm.shape == op.shape:
                    valid_op = op[vm]
                    if valid_op.numel() > 0:
                        loss_dict["stat/opacity_mean_valid"] = float(
                            valid_op.float().mean().item()
                        )
                        loss_dict["stat/opacity_max_valid"] = float(
                            valid_op.float().max().item()
                        )
                        loss_dict["stat/num_points_valid"] = float(vm.sum().item())

        # 2) 点云数量：同时记录 padded/valid 两种口径，避免误判。
        if "xyz" in output and isinstance(output["xyz"], torch.Tensor):
            xyz = output["xyz"]
            # 支持 [T, max_N, 3] / [B, N, 3]
            if xyz.dim() >= 2:
                loss_dict["stat/num_points_padded"] = float(xyz.shape[1])

            counts = output.get("valid_points_count", None)
            if isinstance(counts, torch.Tensor) and counts.numel() > 0:
                # train.py 里 counts 常见是 [T]（每帧有效点数）
                loss_dict["stat/num_points_valid_count_sum"] = float(counts.sum().item())

        # 3) Render alpha 统计：最可靠的“画面是否消失”指标。
        # render_alphas: [T, V, 1, H, W] or [B, V, 1, H, W]
        if "render_alphas" in output and isinstance(output["render_alphas"], torch.Tensor):
            ra = output["render_alphas"].float()
            loss_dict["stat/render_alpha_mean"] = float(ra.mean().item())
            loss_dict["stat/render_alpha_max"] = float(ra.max().item())
            
        return loss_dict
    
    def forward(self, *args, **kwargs):
        raise NotImplementedError('Not implemented for BaseLoss')
