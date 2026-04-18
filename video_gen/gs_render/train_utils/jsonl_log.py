"""可选的 JSONL 格式日志记录（用于自动画曲线/回归对比）。"""
from __future__ import annotations

import json
import os
import time
from typing import Dict


class JsonlLogger:
    """JSONL 格式日志记录器（每行一个 JSON 对象）。"""
    
    def __init__(self, path: str, enabled: bool = True):
        """
        Args:
            path: JSONL 文件路径（如 metrics.jsonl）
            enabled: 是否启用
        """
        self.enabled = enabled
        self.path = path
        if self.enabled:
            os.makedirs(os.path.dirname(path), exist_ok=True)

    def write(
        self, 
        step: int, 
        epoch: int, 
        lr: float, 
        scalars: Dict[str, float]
    ) -> None:
        """
        写入一条 JSONL 记录。
        
        Args:
            step: 全局步数
            epoch: 当前 epoch
            lr: 学习率
            scalars: 所有标量指标（loss/*, metrics/*, stat/*）
        """
        if not self.enabled:
            return
        
        # 构建记录
        rec = {
            "time": time.time(),
            "step": step,
            "epoch": epoch,
            "lr": lr,
            **scalars,  # 扁平化所有指标
        }
        
        # 追加写入（JSONL 格式：每行一个 JSON）
        try:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception as e:
            # 静默失败，不影响训练
            pass
