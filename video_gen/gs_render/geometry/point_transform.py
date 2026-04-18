"""Point / quaternion transforms for gs_render (Torch).

These helpers operate on concrete data (points / quaternions) and are separated
from matrix-only utilities in `geometry/pose_utils.py`.
"""

from __future__ import annotations

import torch

from .quaternion import normalize_quaternion, quat_multiply, rotation_matrix_to_quaternion


def points_ego_to_world(xyz_ego: torch.Tensor, ego2global: torch.Tensor) -> torch.Tensor:
    """Transform Nx3 points from ego to world using ego2global (4x4)."""
    ones = torch.ones(
        (xyz_ego.shape[0], 1), device=xyz_ego.device, dtype=xyz_ego.dtype
    )
    xyz_h = torch.cat([xyz_ego, ones], dim=1)  # [N, 4]
    return (ego2global @ xyz_h.T).T[:, :3]


def points_world_to_ego(xyz_world: torch.Tensor, world2ego: torch.Tensor) -> torch.Tensor:
    """Transform Nx3 points from world to ego using world2ego (4x4)."""
    ones = torch.ones(
        (xyz_world.shape[0], 1), device=xyz_world.device, dtype=xyz_world.dtype
    )
    xyz_h = torch.cat([xyz_world, ones], dim=1)  # [N, 4]
    return (world2ego @ xyz_h.T).T[:, :3]


def quat_ego_to_world(rot_ego_wxyz: torch.Tensor, ego2global: torch.Tensor) -> torch.Tensor:
    """Rotate per-point quaternions from ego frame into world frame.

    rot_world = q(ego->world) ⊗ rot_ego
    """
    r = ego2global[:3, :3]
    q_ego2world = rotation_matrix_to_quaternion(r).to(
        device=rot_ego_wxyz.device, dtype=rot_ego_wxyz.dtype
    )
    q_ego2world = q_ego2world.unsqueeze(0).expand(rot_ego_wxyz.shape[0], 4)
    return normalize_quaternion(quat_multiply(q_ego2world, rot_ego_wxyz))


def quat_world_to_ego(rot_world_wxyz: torch.Tensor, world2ego: torch.Tensor) -> torch.Tensor:
    """Rotate per-point quaternions from world frame into ego frame.

    rot_ego = q(world->ego) ⊗ rot_world
    """
    r = world2ego[:3, :3]
    q_world2ego = rotation_matrix_to_quaternion(r).to(
        device=rot_world_wxyz.device, dtype=rot_world_wxyz.dtype
    )
    q_world2ego = q_world2ego.unsqueeze(0).expand(rot_world_wxyz.shape[0], 4)
    return normalize_quaternion(quat_multiply(q_world2ego, rot_world_wxyz))

