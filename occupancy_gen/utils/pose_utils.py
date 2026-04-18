"""Pose matrix utilities for nuScenes-style metadata.

This file centralizes common, repeatedly used pose construction and conversion
logic (pose composition, relative pose meta), and also provides GS rendering
coordinate helpers (world-to-camera construction, ego/world point+quat transforms).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from pyquaternion import Quaternion
import torch


def make_transform(
    translation: Any,
    rotation_wxyz: Any,
    dtype: np.dtype = np.float64,
) -> np.ndarray:
    """Build a 4x4 transform from translation + quaternion (wxyz).

    Args:
        translation: (3,) translation.
        rotation_wxyz: (4,) quaternion in wxyz convention.
        dtype: numpy dtype for the resulting matrix.

    Returns:
        (4, 4) homogeneous transform matrix.
    """
    t = np.asarray(translation, dtype=dtype).reshape(3)
    q = Quaternion(rotation_wxyz)
    mat = np.eye(4, dtype=dtype)
    mat[:3, :3] = q.rotation_matrix.astype(dtype, copy=False)
    mat[:3, 3] = t
    return mat


def invert_transform(mat: np.ndarray) -> np.ndarray:
    """Invert a 4x4 transform matrix."""
    return np.linalg.inv(mat)


def compose_transforms(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compose two transforms: a @ b."""
    return a @ b


def lidar2global(ego2global: np.ndarray, lidar2ego: np.ndarray) -> np.ndarray:
    """Compute lidar->global from two 4x4 matrices."""
    return compose_transforms(ego2global, lidar2ego)


def relative_transform(to_mat: np.ndarray, from_mat: np.ndarray) -> np.ndarray:
    """Compute relative transform that maps coordinates from `to` to `from`.

    This matches existing code pattern: inv(Pose[i+1]) @ Pose[i].
    """
    return invert_transform(to_mat) @ from_mat


def relative_pose_meta(rel_mat: np.ndarray, dtype: np.dtype = np.float32) -> np.ndarray:
    """Convert a relative transform into a compact pose meta vector.

    Returns concatenated translation (3,) and rotation matrix flattened (9,).
    """
    t = rel_mat[:3, 3].astype(dtype, copy=False)
    r = rel_mat[:3, :3].astype(dtype, copy=False).reshape(-1)
    return np.concatenate((t, r), axis=0).astype(dtype, copy=False)


# =============================================================================
# GS rendering coordinate helpers (Torch)
# =============================================================================


def gs_world2cam_from_e2c(
    e2c: torch.Tensor,
    ego2global: torch.Tensor,
) -> torch.Tensor:
    """Construct world-to-camera matrix for gsplat.

    In the UniScene gs_render pipeline:
    - points are predicted in ego coordinates,
    - e2c is ego->camera,
    - ego2global is ego->world(global).

    gsplat expects viewmats = world->cam, therefore:
        w2c = e2c @ inv(ego2global)
    """
    return e2c @ torch.linalg.inv(ego2global)


def gs_points_ego_to_world(xyz_ego: torch.Tensor, ego2global: torch.Tensor) -> torch.Tensor:
    """Transform Nx3 points from ego to world using ego2global (4x4)."""
    ones = torch.ones((xyz_ego.shape[0], 1), device=xyz_ego.device, dtype=xyz_ego.dtype)
    xyz_h = torch.cat([xyz_ego, ones], dim=1)  # [N, 4]
    return (ego2global @ xyz_h.T).T[:, :3]


def _normalize_quaternion_wxyz(q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return q / (torch.linalg.norm(q, dim=-1, keepdim=True) + eps)


def _quat_multiply_wxyz(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    w1, x1, y1, z1 = q1.unbind(dim=-1)
    w2, x2, y2, z2 = q2.unbind(dim=-1)
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    return torch.stack((w, x, y, z), dim=-1)


def _rotation_matrix_to_quaternion_wxyz(r: torch.Tensor) -> torch.Tensor:
    if r.shape != (3, 3):
        raise ValueError(f"r must be (3, 3), got {tuple(r.shape)}")

    m00, m01, m02 = r[0, 0], r[0, 1], r[0, 2]
    m10, m11, m12 = r[1, 0], r[1, 1], r[1, 2]
    m20, m21, m22 = r[2, 0], r[2, 1], r[2, 2]

    trace = m00 + m11 + m22
    if trace > 0.0:
        s = torch.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (m21 - m12) / s
        y = (m02 - m20) / s
        z = (m10 - m01) / s
    elif (m00 > m11) and (m00 > m22):
        s = torch.sqrt(1.0 + m00 - m11 - m22) * 2.0
        w = (m21 - m12) / s
        x = 0.25 * s
        y = (m01 + m10) / s
        z = (m02 + m20) / s
    elif m11 > m22:
        s = torch.sqrt(1.0 + m11 - m00 - m22) * 2.0
        w = (m02 - m20) / s
        x = (m01 + m10) / s
        y = 0.25 * s
        z = (m12 + m21) / s
    else:
        s = torch.sqrt(1.0 + m22 - m00 - m11) * 2.0
        w = (m10 - m01) / s
        x = (m02 + m20) / s
        y = (m12 + m21) / s
        z = 0.25 * s

    return _normalize_quaternion_wxyz(torch.stack((w, x, y, z)))


def gs_quat_ego_to_world(rot_ego_wxyz: torch.Tensor, ego2global: torch.Tensor) -> torch.Tensor:
    """Rotate per-point quaternions from ego frame into world frame.

    rot_world = q(ego->world) ⊗ rot_ego
    """
    r = ego2global[:3, :3]
    q_ego2world = _rotation_matrix_to_quaternion_wxyz(r).to(
        device=rot_ego_wxyz.device, dtype=rot_ego_wxyz.dtype
    )
    q_ego2world = q_ego2world.unsqueeze(0).expand(rot_ego_wxyz.shape[0], 4)
    return _normalize_quaternion_wxyz(_quat_multiply_wxyz(q_ego2world, rot_ego_wxyz))

