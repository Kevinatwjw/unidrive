"""Pose/transform helpers for gs_render (Torch).

This module intentionally contains **only matrix-level transforms**.

Concrete point / quaternion transforms are defined elsewhere (see
`geometry/point_transform.py`) to keep responsibilities clear.
"""

from __future__ import annotations

import torch


def invert_transform(mat: torch.Tensor) -> torch.Tensor:
    """Invert a 4x4 transform matrix."""
    return torch.linalg.inv(mat)


def compose_transforms(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Compose two transforms: a @ b."""
    return a @ b



def world2cam_from_e2c(e2c: torch.Tensor, ego2global: torch.Tensor) -> torch.Tensor:
    """Construct world-to-camera matrix for gsplat.

    Args:
        e2c: (4, 4) ego -> camera.
        ego2global: (4, 4) ego -> world(global).

    Returns:
        (4, 4) world -> camera.
    """
    return e2c @ invert_transform(ego2global)


def world2ego_from_ego2global(ego2global: torch.Tensor) -> torch.Tensor:
    """Compute world-to-ego transform from ego-to-global.

    This is simply the inverse of ego2global.

    Args:
        ego2global: (4, 4) or (*, 4, 4) ego -> world(global) transform.

    Returns:
        (4, 4) or (*, 4, 4) world -> ego transform.
    """
    return invert_transform(ego2global)


def get_projection_matrix_c(
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    W: int,
    H: int,
    znear: float,
    zfar: float,
) -> torch.Tensor:
    """Build OpenGL-style projection matrix from camera intrinsics.

    This function computes the projection matrix that maps points in camera
    coordinates to NDC (Normalized Device Coordinates) space [-1, 1] for x/y.

    Formula derivation (pinhole camera model):
    - For pixel u=0: x_phys = (0 - cx) * znear / fx = -cx * znear / fx
    - For pixel u=W: x_phys = (W - cx) * znear / fx
    - Similarly for y (v) axis.

    Args:
        fx: Focal length in x direction (pixels).
        fy: Focal length in y direction (pixels).
        cx: Principal point x coordinate (pixels).
        cy: Principal point y coordinate (pixels).
        W: Image width (pixels).
        H: Image height (pixels).
        znear: Near plane distance.
        zfar: Far plane distance.

    Returns:
        (4, 4) projection matrix in row-major format (PyTorch convention).
        Note: CUDA rasterizers typically expect column-major, so callers
        should transpose before passing to CUDA.
    """
    # Compute physical boundaries at near plane using pinhole model
    # left: pixel u=0 -> x = (0 - cx) * znear / fx
    left = (0.0 - cx) * (znear / fx)
    # right: pixel u=W -> x = (W - cx) * znear / fx
    right = (W - cx) * (znear / fx)

    # top / bottom: match model_wrapper / OpenGL convention.
    # Camera y-axis up, image v down: top (v=0) -> +y, bottom (v=H) -> -y.
    top = cy * (znear / fy)
    bottom = -(H - cy) * (znear / fy)

    P = torch.zeros(4, 4, dtype=torch.float32)

    # Scale factors: map [left, right] -> [-1, 1] and [bottom, top] -> [-1, 1]
    # The 2.0 comes from NDC range length: (+1) - (-1) = 2
    P[0, 0] = 2.0 * znear / (right - left)
    P[1, 1] = 2.0 * znear / (top - bottom)

    # Shear/offset terms: center the principal point offset
    P[0, 2] = (right + left) / (right - left)
    P[1, 2] = (top + bottom) / (top - bottom)

    # Depth mapping: [znear, zfar] -> [0, 1] (or [-1, 1] depending on convention)
    P[3, 2] = 1.0
    P[2, 2] = zfar / (zfar - znear)
    P[2, 3] = -(zfar * znear) / (zfar - znear)

    return P

