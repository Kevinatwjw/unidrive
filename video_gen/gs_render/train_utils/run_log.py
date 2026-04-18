"""统一管理训练日志：终端输出 + log.txt + 启动信息记录。"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
from dataclasses import dataclass
from typing import Any, Dict

import torch


@dataclass
class RunLogger:
    """统一管理训练日志输出。"""
    
    logger: Any  # logging.Logger
    rank: int
    log_dir: str

    def log_once(self, args: Any) -> None:
        """记录启动信息（只执行一次，写入 log.txt）。"""
        if self.rank != 0:
            return
        
        self.logger.info("=" * 80)
        self.logger.info("RUN START")
        self.logger.info("=" * 80)
        
        # 命令行
        self.logger.info("cmd: %s", " ".join(sys.argv))
        
        # 参数
        args_dict = vars(args) if hasattr(args, "__dict__") else args
        self.logger.info("args: %s", json.dumps(args_dict, indent=2, default=str))
        
        # 系统信息
        self.logger.info("host: %s", socket.gethostname())
        self.logger.info("cuda_available: %s", torch.cuda.is_available())
        if torch.cuda.is_available():
            self.logger.info("cuda_version: %s", torch.version.cuda)
            self.logger.info("gpu_count: %d", torch.cuda.device_count())
            for i in range(torch.cuda.device_count()):
                self.logger.info("  gpu[%d]: %s", i, torch.cuda.get_device_name(i))
        
        # Git commit（可选）
        try:
            commit = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], 
                stderr=subprocess.DEVNULL,
                cwd=os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
            ).decode().strip()
            self.logger.info("git_commit: %s", commit)
        except Exception:
            self.logger.info("git_commit: (not available)")
        
        # 训练配置
        self.logger.info("world_size: %d", int(os.environ.get("WORLD_SIZE", "1")))
        self.logger.info("rank: %d", self.rank)
        self.logger.info("seed: %d", getattr(args, "seed", None))
        self.logger.info("mixed_precision: False (full precision)")
        
        self.logger.info("=" * 80)
        self.logger.info("INIT DONE")
        self.logger.info("=" * 80)

    def format_block(
        self, 
        epoch: int, 
        step: int, 
        lr: float, 
        T: int, 
        scalars: Dict[str, float]
    ) -> str:
        """格式化训练日志块（三段式：loss / metrics / stat）。"""
        # 提取各类型指标
        loss_parts = [
            f"{k.replace('loss/', '')}={v:.4f}" 
            for k, v in sorted(scalars.items()) 
            if k.startswith("loss/")
        ]
        metric_parts = [
            f"{k.replace('metrics/', '')}={v:.4f}" 
            for k, v in sorted(scalars.items()) 
            if k.startswith("metrics/")
        ]
        stat_parts = [
            f"{k.replace('stat/', '')}={v:.4f}" 
            for k, v in sorted(scalars.items()) 
            if k.startswith("stat/")
        ]
        
        # 构建输出块
        lines = [
            f"ep={epoch} step={step} lr={lr:.2e} T={T}",
            "  loss: " + (" ".join(loss_parts) if loss_parts else "(none)"),
        ]
        if metric_parts:
            lines.append("  metrics: " + " ".join(metric_parts))
        if stat_parts:
            lines.append("  stat: " + " ".join(stat_parts))
        
        return "\n".join(lines)

    def log_step(self, block: str) -> None:
        """记录训练步骤日志（写入 log.txt）。"""
        if self.rank != 0:
            return
        self.logger.info("[Train]\n%s", block)

    def log_checkpoint(
        self,
        step: int,
        epoch: int,
        ckpt_path: str,
        weights_path: str | None,
        loss: float,
    ) -> None:
        """记录 checkpoint 保存信息。"""
        if self.rank != 0:
            return
        if weights_path:
            self.logger.info(
                "[Checkpoint] step=%d epoch=%d loss=%.4f\n  ckpt: %s\n  weights: %s",
                step, epoch, loss, ckpt_path, weights_path
            )
        else:
            self.logger.info(
                "[Checkpoint] step=%d epoch=%d loss=%.4f\n  ckpt: %s",
                step, epoch, loss, ckpt_path
            )
