"""Quaternion utilities.

All quaternions in this project use the **wxyz** convention.
"""

from __future__ import annotations

import torch


def normalize_quaternion(q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """L2-normalize quaternion(s) in wxyz convention.

    Args:
        q: Tensor of shape (..., 4) in [w, x, y, z].
        eps: Numerical epsilon.

    Returns:
        Tensor with the same shape as q.
    """
    return q / (torch.linalg.norm(q, dim=-1, keepdim=True) + eps)


def quat_multiply(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Hamilton product: q = q1 ⊗ q2 (wxyz).

    Supports broadcasting on leading dimensions.

    Args:
        q1: (..., 4)
        q2: (..., 4)

    Returns:
        (..., 4)
    """
    w1, x1, y1, z1 = q1.unbind(dim=-1)
    w2, x2, y2, z2 = q2.unbind(dim=-1)
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    return torch.stack((w, x, y, z), dim=-1)


def rotation_matrix_to_quaternion(r: torch.Tensor) -> torch.Tensor:
    """Convert a rotation matrix (3,3) to quaternion [w, x, y, z].

    Args:
        r: (3, 3) rotation matrix.

    Returns:
        (4,) quaternion in wxyz.
    """
    if r.shape != (3, 3):
        raise ValueError(f"r must be (3, 3), got {tuple(r.shape)}")

    m00, m01, m02 = r[0, 0], r[0, 1], r[0, 2]
    m10, m11, m12 = r[1, 0], r[1, 1], r[1, 2]
    m20, m21, m22 = r[2, 0], r[2, 1], r[2, 2]

    trace = m00 + m11 + m22
    if trace > 0.0:
        s = torch.sqrt(trace + 1.0) * 2.0  # s = 4*w
        w = 0.25 * s
        x = (m21 - m12) / s
        y = (m02 - m20) / s
        z = (m10 - m01) / s
    elif (m00 > m11) and (m00 > m22):
        s = torch.sqrt(1.0 + m00 - m11 - m22) * 2.0  # s = 4*x
        w = (m21 - m12) / s
        x = 0.25 * s
        y = (m01 + m10) / s
        z = (m02 + m20) / s
    elif m11 > m22:
        s = torch.sqrt(1.0 + m11 - m00 - m22) * 2.0  # s = 4*y
        w = (m02 - m20) / s
        x = (m01 + m10) / s
        y = 0.25 * s
        z = (m12 + m21) / s
    else:
        s = torch.sqrt(1.0 + m22 - m00 - m11) * 2.0  # s = 4*z
        w = (m10 - m01) / s
        x = (m02 + m20) / s
        y = (m12 + m21) / s
        z = 0.25 * s

    q = torch.stack((w, x, y, z))
    return normalize_quaternion(q)

