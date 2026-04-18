"""TensorBoard logging helpers for gs_render training."""
from __future__ import annotations
from typing import Dict, Optional

try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:  # pragma: no cover
    SummaryWriter = None


class TensorboardLogger:
    def __init__(self, log_dir: str, enabled: bool = True) -> None:
        self.writer: Optional["SummaryWriter"] = None
        if enabled and SummaryWriter is not None:
            self.writer = SummaryWriter(log_dir=log_dir)

    def log_train(
        self,
        step: int,
        loss_dict: Dict[str, float],
        total_loss: float,
        lifespan_loss: float,
        lr: float,
    ) -> None:
        if self.writer is None:
            return

        # 统一：train/loss/*
        self.writer.add_scalar("train/loss/total", float(total_loss), step)
        self.writer.add_scalar("train/loss/lifespan", float(lifespan_loss), step)

        # 单独：train/lr
        self.writer.add_scalar("train/lr", float(lr), step)

        # loss_dict: 只把 loss/* -> train/loss/<name>
        #          stat/* -> train/stat/<name>
        for key, val in loss_dict.items():
            if not isinstance(val, (int, float)):
                continue
            k = str(key).lstrip("/")

            if k.startswith("loss/"):
                name = k[len("loss/"):]
                # 避免重复写 total（因为我们上面显式写了 total）
                if name == "total":
                    continue
                self.writer.add_scalar(f"train/loss/{name}", float(val), step)

            elif k.startswith("stat/"):
                name = k[len("stat/"):]
                self.writer.add_scalar(f"train/stat/{name}", float(val), step)

            elif k.startswith("metrics/"):
                name = k[len("metrics/"):]
                self.writer.add_scalar(f"train/metrics/{name}", float(val), step)

            # 其他前缀：默认不记录

    def log_metrics(self, step: int, metrics: Dict[str, float]) -> None:
        if self.writer is None:
            return
        for key, val in metrics.items():
            if isinstance(val, (int, float)):
                self.writer.add_scalar(f"metrics/{key}", float(val), step)

    def close(self) -> None:
        if self.writer is not None:
            self.writer.close()
