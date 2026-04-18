"""Gaussian Splatting 相关数学函数。

[Math] Gaussian Covariance construction, inverse activations
包含 Gaussian 协方差构建和逆激活函数。

参考实现：
- gaussian-splatting/utils/general_utils.py

四元数格式约定：**[w, x, y, z]** (scalar-first)
"""

import torch
from torch import Tensor

from .rotation import build_rotation, quaternion_to_rotation_matrix


def inverse_sigmoid(x: Tensor) -> Tensor:
    """Sigmoid 的逆函数。

    参考 gaussian-splatting 官方实现。

    Args:
        x: 输入张量，值域 (0, 1)。

    Returns:
        logit 值。
    """
    return torch.log(x / (1 - x))


def build_covariance_matrix(rot: Tensor, scale: Tensor) -> Tensor:
    """构建协方差矩阵。

    从旋转和缩放构建 3D Gaussian 的协方差矩阵。
    Σ = R * S * S^T * R^T

    Args:
        rot: 旋转四元数 [..., 4]（格式 [w, x, y, z]）或旋转矩阵 [..., 3, 3]。
        scale: 缩放向量 [..., 3]。

    Returns:
        协方差矩阵 [..., 3, 3]。
    """
    if rot.shape[-1] == 4:
        rotation_mat = quaternion_to_rotation_matrix(rot)
    elif rot.shape[-2:] == (3, 3):
        rotation_mat = rot
    else:
        raise ValueError(f"Unsupported rotation format: {rot.shape}")

    # 构建缩放矩阵
    scale_mat = torch.diag_embed(scale)  # [..., 3, 3]

    # 协方差: R * S * S^T * R^T
    return rotation_mat @ scale_mat @ scale_mat.transpose(-2, -1) @ rotation_mat.transpose(-2, -1)


def build_scaling_rotation(s: Tensor, r: Tensor) -> Tensor:
    """构建 L = R @ S 矩阵（gaussian-splatting 官方接口）。

    用于 3DGS 的协方差分解：Σ = L @ L^T

    Args:
        s: 缩放 [N, 3]。
        r: 四元数 [N, 4]，格式 [w, x, y, z]。

    Returns:
        L 矩阵 [N, 3, 3]。
    """
    R = build_rotation(r)

    L = torch.zeros((s.shape[0], 3, 3), dtype=s.dtype, device=s.device)
    L[:, 0, 0] = s[:, 0]
    L[:, 1, 1] = s[:, 1]
    L[:, 2, 2] = s[:, 2]

    return R @ L


def strip_lowerdiag(L: Tensor) -> Tensor:
    """提取协方差矩阵的下三角元素（6 个独立参数）。

    gaussian-splatting 官方接口。

    Args:
        L: 协方差矩阵 [N, 3, 3]。

    Returns:
        下三角元素 [N, 6]。
    """
    uncertainty = torch.zeros((L.shape[0], 6), dtype=L.dtype, device=L.device)

    uncertainty[:, 0] = L[:, 0, 0]
    uncertainty[:, 1] = L[:, 0, 1]
    uncertainty[:, 2] = L[:, 0, 2]
    uncertainty[:, 3] = L[:, 1, 1]
    uncertainty[:, 4] = L[:, 1, 2]
    uncertainty[:, 5] = L[:, 2, 2]

    return uncertainty


def strip_symmetric(sym: Tensor) -> Tensor:
    """提取对称矩阵的独立元素。

    gaussian-splatting 官方接口（strip_lowerdiag 的别名）。
    """
    return strip_lowerdiag(sym)
