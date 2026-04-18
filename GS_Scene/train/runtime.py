"""运行时与分布式工具：随机种子、rank、进程组、坐标变换等。"""

from __future__ import annotations

import os
import random

import numpy as np
import torch
import torch.distributed as dist
from torch import Tensor


def seed_everything(seed: int = 42) -> None:
    """固定随机种子，尽量保证可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def is_dist() -> bool:
    return dist.is_available() and dist.is_initialized()


def get_rank() -> int:
    return dist.get_rank() if is_dist() else 0


def get_world_size() -> int:
    return dist.get_world_size() if is_dist() else 1


def is_main() -> bool:
    return get_rank() == 0


def setup_dist() -> None:
    """Initialize process group from torchrun env vars."""
    if "RANK" not in os.environ:
        return
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)


def cleanup_dist() -> None:
    if is_dist():
        dist.destroy_process_group()


def ego2camera_w2c(sensor2ego: Tensor) -> Tensor:
    """Convert sensor2ego [4, 4] to world-to-camera (w2c) matrix."""
    return torch.inverse(sensor2ego)

