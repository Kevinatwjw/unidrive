"""几何工具函数。

[Math] 坐标转换, 投影, 协方差构建
包含完整的坐标系转换工具：ego, world, camera 坐标系之间的转换。

参考实现：
- dggt/utils/geometry.py
- gaussian-splatting/utils/general_utils.py

四元数格式约定：**[w, x, y, z]** (scalar-first)
"""

from typing import Tuple

import torch
import torch.nn.functional as F
from torch import Tensor

# 从 rotation.py 导入旋转相关函数，避免重复定义
from .rotation import (
    axis_angle_to_matrix,
    matrix_to_rotation_6d,
    normalize_quaternion,
    quaternion_multiply,
    quaternion_to_rotation_matrix,
    rotation_6d_to_matrix,
    rotation_matrix_to_quaternion,
)

__all__ = [
    # 重新导出旋转函数
    "rotation_6d_to_matrix",
    "rotation_matrix_to_quaternion",
    "quaternion_to_rotation_matrix",
    "matrix_to_rotation_6d",
    "axis_angle_to_matrix",
    # 几何函数
    "transform_coordinates",
    "inverse_sigmoid",
    "build_covariance_matrix",
    "invert_transform",
    "compose_transforms",
    "points_ego_to_world",
    "points_world_to_ego",
    "points_camera_to_world",
    "points_world_to_camera",
    "quat_ego_to_world",
    "quat_world_to_ego",
    "world2cam_from_e2c",
    "world2ego_from_ego2global",
    "get_projection_matrix",
    "depth_to_cam_coords",
    "depth_to_world_coords",
    "get_plucker_rays",
]


# ============================================================================
# 基础工具函数
# ============================================================================


def transform_coordinates(coords: Tensor, transform_matrix: Tensor) -> Tensor:
    """坐标转换（齐次坐标变换）。

    Args:
        coords: 输入坐标 [N, 3] 或 [..., 3]。
        transform_matrix: 变换矩阵 [4, 4] 或 [..., 4, 4]。

    Returns:
        转换后的坐标 [N, 3] 或 [..., 3]。
    """
    # 转换为齐次坐标
    ones = torch.ones(
        coords.shape[:-1] + (1,), dtype=coords.dtype, device=coords.device
    )
    coords_homo = torch.cat([coords, ones], dim=-1)  # [..., 4]

    # 应用变换
    if transform_matrix.dim() == 2:
        coords_transformed = coords_homo @ transform_matrix.T
    else:
        coords_transformed = (
            coords_homo.unsqueeze(-2) @ transform_matrix.transpose(-2, -1)
        ).squeeze(-2)

    return coords_transformed[..., :3]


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


# ============================================================================
# 矩阵操作
# ============================================================================


def invert_transform(mat: Tensor) -> Tensor:
    """求 4x4 变换矩阵的逆矩阵。"""
    return torch.linalg.inv(mat)


def compose_transforms(a: Tensor, b: Tensor) -> Tensor:
    """组合两个变换矩阵：a @ b。

    注意：先应用 b，再应用 a。
    """
    return a @ b


# ============================================================================
# 坐标系转换
# ============================================================================


def points_ego_to_world(xyz_ego: Tensor, ego2global: Tensor) -> Tensor:
    """将点从 ego 坐标系转换到 world 坐标系。"""
    return transform_coordinates(xyz_ego, ego2global)


def points_world_to_ego(xyz_world: Tensor, world2ego: Tensor) -> Tensor:
    """将点从 world 坐标系转换到 ego 坐标系。"""
    return transform_coordinates(xyz_world, world2ego)


def points_camera_to_world(xyz_camera: Tensor, camera2world: Tensor) -> Tensor:
    """将点从 camera 坐标系转换到 world 坐标系。"""
    return transform_coordinates(xyz_camera, camera2world)


def points_world_to_camera(xyz_world: Tensor, world2camera: Tensor) -> Tensor:
    """将点从 world 坐标系转换到 camera 坐标系。"""
    return transform_coordinates(xyz_world, world2camera)


def quat_ego_to_world(rot_ego: Tensor, ego2global: Tensor) -> Tensor:
    """将四元数旋转从 ego 坐标系转换到 world 坐标系。

    使用四元数乘法：rot_world = q(ego->world) ⊗ rot_ego

    Args:
        rot_ego: Ego 坐标系下的四元数 [N, 4]，格式 [w, x, y, z]。
        ego2global: Ego 到 World 的变换矩阵 [4, 4]。

    Returns:
        World 坐标系下的四元数 [N, 4]，格式 [w, x, y, z]。
    """
    # 提取旋转矩阵
    if ego2global.dim() == 2:
        r = ego2global[:3, :3]
    else:
        r = ego2global[..., :3, :3]

    # 转换为四元数
    q_ego2world = rotation_matrix_to_quaternion(r)

    # 广播处理
    if q_ego2world.dim() == 1:
        q_ego2world = q_ego2world.unsqueeze(0).expand(rot_ego.shape[0], 4)

    # 四元数乘法
    result = quaternion_multiply(q_ego2world, rot_ego)
    return normalize_quaternion(result)


def quat_world_to_ego(rot_world: Tensor, world2ego: Tensor) -> Tensor:
    """将四元数旋转从 world 坐标系转换到 ego 坐标系。

    Args:
        rot_world: World 坐标系下的四元数 [N, 4]，格式 [w, x, y, z]。
        world2ego: World 到 Ego 的变换矩阵 [4, 4]。

    Returns:
        Ego 坐标系下的四元数 [N, 4]，格式 [w, x, y, z]。
    """
    # 提取旋转矩阵
    if world2ego.dim() == 2:
        r = world2ego[:3, :3]
    else:
        r = world2ego[..., :3, :3]

    # 转换为四元数
    q_world2ego = rotation_matrix_to_quaternion(r)

    # 广播处理
    if q_world2ego.dim() == 1:
        q_world2ego = q_world2ego.unsqueeze(0).expand(rot_world.shape[0], 4)

    # 四元数乘法
    result = quaternion_multiply(q_world2ego, rot_world)
    return normalize_quaternion(result)


def world2cam_from_e2c(e2c: Tensor, ego2global: Tensor) -> Tensor:
    """从 ego2camera 和 ego2global 构建 world2camera 矩阵。

    用于 gsplat 渲染器。

    Args:
        e2c: Ego 到 Camera 的变换矩阵 [4, 4]。
        ego2global: Ego 到 World 的变换矩阵 [4, 4]。

    Returns:
        World 到 Camera 的变换矩阵 [4, 4]。
    """
    world2ego = invert_transform(ego2global)
    return e2c @ world2ego


def world2ego_from_ego2global(ego2global: Tensor) -> Tensor:
    """从 ego2global 计算 world2ego 变换。"""
    return invert_transform(ego2global)


# ============================================================================
# 相机投影
# ============================================================================


def get_projection_matrix(
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    W: int,
    H: int,
    znear: float,
    zfar: float,
) -> Tensor:
    """从相机内参构建 OpenGL 风格的投影矩阵。

    Args:
        fx, fy: 焦距（像素）。
        cx, cy: 主点坐标（像素）。
        W, H: 图像宽高（像素）。
        znear, zfar: 近远平面距离。

    Returns:
        投影矩阵 [4, 4]。
    """
    left = (0.0 - cx) * (znear / fx)
    right = (W - cx) * (znear / fx)
    top = cy * (znear / fy)
    bottom = -(H - cy) * (znear / fy)

    P = torch.zeros(4, 4, dtype=torch.float32)

    P[0, 0] = 2.0 * znear / (right - left)
    P[1, 1] = 2.0 * znear / (top - bottom)
    P[0, 2] = (right + left) / (right - left)
    P[1, 2] = (top + bottom) / (top - bottom)
    P[3, 2] = 1.0
    P[2, 2] = zfar / (zfar - znear)
    P[2, 3] = -(zfar * znear) / (zfar - znear)

    return P


def depth_to_cam_coords(depth_map: Tensor, intrinsics: Tensor) -> Tensor:
    """将深度图转换为相机坐标系下的 3D 点。

    Args:
        depth_map: 深度图 [H, W] 或 [B, H, W]。
        intrinsics: 相机内参矩阵 [3, 3] 或 [B, 3, 3]。

    Returns:
        相机坐标系下的 3D 点 [H, W, 3] 或 [B, H, W, 3]。
    """
    device = depth_map.device
    squeeze_batch = False

    if depth_map.dim() == 2:
        squeeze_batch = True
        depth_map = depth_map.unsqueeze(0)
        intrinsics = intrinsics.unsqueeze(0)

    B, H, W = depth_map.shape

    # 生成像素网格
    v, u = torch.meshgrid(
        torch.arange(H, device=device, dtype=torch.float32),
        torch.arange(W, device=device, dtype=torch.float32),
        indexing="ij",
    )
    u = u.unsqueeze(0).expand(B, -1, -1)
    v = v.unsqueeze(0).expand(B, -1, -1)

    # 反投影
    fx = intrinsics[:, 0, 0].view(B, 1, 1)
    fy = intrinsics[:, 1, 1].view(B, 1, 1)
    cx = intrinsics[:, 0, 2].view(B, 1, 1)
    cy = intrinsics[:, 1, 2].view(B, 1, 1)

    x = (u - cx) * depth_map / fx
    y = (v - cy) * depth_map / fy
    z = depth_map

    cam_coords = torch.stack([x, y, z], dim=-1)

    if squeeze_batch:
        cam_coords = cam_coords.squeeze(0)

    return cam_coords


def depth_to_world_coords(
    depth_map: Tensor,
    extrinsics: Tensor,
    intrinsics: Tensor,
) -> Tuple[Tensor, Tensor]:
    """将深度图转换为世界坐标系下的 3D 点。

    Args:
        depth_map: 深度图 [H, W] 或 [B, H, W]。
        extrinsics: 相机外参（camera2world）[4, 4] 或 [B, 4, 4]。
        intrinsics: 相机内参矩阵 [3, 3] 或 [B, 3, 3]。

    Returns:
        world_coords: 世界坐标系下的 3D 点。
        cam_coords: 相机坐标系下的 3D 点。
    """
    cam_coords = depth_to_cam_coords(depth_map, intrinsics)

    if cam_coords.dim() == 3:
        H, W, _ = cam_coords.shape
        cam_coords_flat = cam_coords.reshape(-1, 3)
        world_coords_flat = points_camera_to_world(cam_coords_flat, extrinsics)
        world_coords = world_coords_flat.reshape(H, W, 3)
    else:
        B, H, W, _ = cam_coords.shape
        cam_coords_flat = cam_coords.reshape(B, -1, 3)
        world_coords_flat = points_camera_to_world(cam_coords_flat, extrinsics)
        world_coords = world_coords_flat.reshape(B, H, W, 3)

    return world_coords, cam_coords


def get_plucker_rays(intrinsics: Tensor, c2w: Tensor, H: int, W: int) -> Tensor:
    """生成 Plücker 射线嵌入 (Direction + Moment)。

    参考 dggt/utils/geometry.py 实现。

    Args:
        intrinsics: 相机内参 [B, 3, 3] 或 [B, 4, 4]。
        c2w: 相机到世界的变换矩阵 [B, 4, 4]。
        H, W: 图像高宽。

    Returns:
        rays: [B, 6, H, W]（通道优先格式）。
            前 3 通道为方向 d，后 3 通道为力矩 m = o × d。
    """
    device = intrinsics.device
    B = intrinsics.shape[0]

    # 1. 生成像素网格
    v, u = torch.meshgrid(
        torch.arange(H, device=device, dtype=torch.float32) + 0.5,
        torch.arange(W, device=device, dtype=torch.float32) + 0.5,
        indexing="ij",
    )
    uv1 = (
        torch.stack([u, v, torch.ones_like(u)], dim=-1)
        .unsqueeze(0)
        .expand(B, -1, -1, -1)
    )

    # 2. 计算相机坐标系下的方向向量
    inv_K = torch.linalg.inv(intrinsics[:, :3, :3])
    uv1_flat = uv1.reshape(B, H * W, 3)
    rays_d_cam_flat = uv1_flat @ inv_K.transpose(1, 2)
    rays_d_cam = rays_d_cam_flat.reshape(B, H, W, 3)

    # 3. 转换到世界坐标系
    rot = c2w[:, :3, :3]
    rays_d_cam_flat = rays_d_cam.reshape(B, H * W, 3)
    d_world_flat = rays_d_cam_flat @ rot.transpose(1, 2)
    d_world = d_world_flat.reshape(B, H, W, 3)

    # 归一化
    d_world = F.normalize(d_world, dim=-1, eps=1e-9)

    # 4. 射线原点
    o_world = c2w[:, :3, 3].view(B, 1, 1, 3).expand_as(d_world)

    # 5. Plücker 力矩
    m = torch.cross(o_world, d_world, dim=-1)

    # 6. 拼接并调整维度
    plucker = torch.cat([d_world, m], dim=-1).permute(0, 3, 1, 2)

    return plucker
