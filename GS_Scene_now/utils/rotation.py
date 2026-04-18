"""旋转相关数学函数。

[Math] Rotation Matrix, Quaternions, 6D conversion
基于 PyTorch3D 官方实现，确保数值稳定性。

参考实现：
- dggt/dggt/utils/rotation.py (PyTorch3D modified)
- gaussian-splatting/utils/general_utils.py
- gs_render/geometry/quaternion.py

四元数格式约定：**[w, x, y, z]** (scalar-first)
这与以下库/框架保持一致：
- gaussian-splatting 官方
- nuScenes / pyquaternion
- gs_render
- 大多数 3D 图形库
"""

import torch
import torch.nn.functional as F
from torch import Tensor


# ============================================================================
# 四元数 <-> 旋转矩阵
# ============================================================================


def _sqrt_positive_part(x: Tensor) -> Tensor:
    """计算 sqrt(max(0, x))，在 x=0 处梯度为 0。

    PyTorch3D 的数值稳定性技巧。
    """
    ret = torch.zeros_like(x)
    positive_mask = x > 0
    if torch.is_grad_enabled():
        ret[positive_mask] = torch.sqrt(x[positive_mask])
    else:
        ret = torch.where(positive_mask, torch.sqrt(x), ret)
    return ret


def normalize_quaternion(quat: Tensor, eps: float = 1e-8) -> Tensor:
    """归一化四元数。

    Args:
        quat: 四元数 [..., 4]，格式 [w, x, y, z]。

    Returns:
        归一化的四元数 [..., 4]。
    """
    return quat / (torch.linalg.norm(quat, dim=-1, keepdim=True) + eps)


def standardize_quaternion(quaternions: Tensor) -> Tensor:
    """标准化四元数，确保实部 (w) 非负。

    Args:
        quaternions: 四元数 [..., 4]，格式 [w, x, y, z]。

    Returns:
        标准化的四元数 [..., 4]。
    """
    return torch.where(quaternions[..., 0:1] < 0, -quaternions, quaternions)


def quaternion_to_rotation_matrix(quat: Tensor) -> Tensor:
    """将四元数转换为旋转矩阵。

    基于 PyTorch3D 的实现，数值稳定。

    Args:
        quat: 四元数 [..., 4]，格式 [w, x, y, z]。

    Returns:
        旋转矩阵 [..., 3, 3]。
    """
    # 提取分量: [w, x, y, z]
    w, x, y, z = torch.unbind(quat, dim=-1)

    # 计算 2 / ||q||^2（自动处理归一化）
    two_s = 2.0 / (quat * quat).sum(dim=-1)

    # 构建旋转矩阵元素
    o = torch.stack(
        (
            1 - two_s * (y * y + z * z),
            two_s * (x * y - z * w),
            two_s * (x * z + y * w),
            two_s * (x * y + z * w),
            1 - two_s * (x * x + z * z),
            two_s * (y * z - x * w),
            two_s * (x * z - y * w),
            two_s * (y * z + x * w),
            1 - two_s * (x * x + y * y),
        ),
        dim=-1,
    )
    return o.reshape(quat.shape[:-1] + (3, 3))


def rotation_matrix_to_quaternion(matrix: Tensor) -> Tensor:
    """将旋转矩阵转换为四元数。

    基于 PyTorch3D 的数值稳定实现。

    Args:
        matrix: 旋转矩阵 [..., 3, 3]。

    Returns:
        四元数 [..., 4]，格式 [w, x, y, z]。
    """
    if matrix.size(-1) != 3 or matrix.size(-2) != 3:
        raise ValueError(f"Invalid rotation matrix shape {matrix.shape}")

    batch_dim = matrix.shape[:-2]
    m00, m01, m02, m10, m11, m12, m20, m21, m22 = torch.unbind(
        matrix.reshape(batch_dim + (9,)), dim=-1
    )

    # 计算四种可能的四元数绝对值
    q_abs = _sqrt_positive_part(
        torch.stack(
            [
                1.0 + m00 + m11 + m22,  # 4 * w^2
                1.0 + m00 - m11 - m22,  # 4 * x^2
                1.0 - m00 + m11 - m22,  # 4 * y^2
                1.0 - m00 - m11 + m22,  # 4 * z^2
            ],
            dim=-1,
        )
    )

    # 计算四种可能的四元数（每个乘以 w, x, y, z 之一）
    # 输出格式: [w, x, y, z]
    quat_by_wxyz = torch.stack(
        [
            torch.stack([q_abs[..., 0] ** 2, m21 - m12, m02 - m20, m10 - m01], dim=-1),
            torch.stack([m21 - m12, q_abs[..., 1] ** 2, m10 + m01, m02 + m20], dim=-1),
            torch.stack([m02 - m20, m10 + m01, q_abs[..., 2] ** 2, m12 + m21], dim=-1),
            torch.stack([m10 - m01, m20 + m02, m21 + m12, q_abs[..., 3] ** 2], dim=-1),
        ],
        dim=-2,
    )

    # 选择条件数最好的那个（分母最大）
    flr = torch.tensor(0.1, dtype=q_abs.dtype, device=q_abs.device)
    quat_candidates = quat_by_wxyz / (2.0 * q_abs[..., None].clamp(min=flr))

    # 选择 q_abs 最大的候选
    out = quat_candidates[
        F.one_hot(q_abs.argmax(dim=-1), num_classes=4) > 0.5, :
    ].reshape(batch_dim + (4,))

    # 标准化（确保 w >= 0）
    return standardize_quaternion(out)


# ============================================================================
# 6D 旋转表示 (基于 CVPR 2019 论文)
# ============================================================================


def rotation_6d_to_matrix(d6: Tensor) -> Tensor:
    """将 6D 旋转表示转换为旋转矩阵（Gram-Schmidt 正交化）。

    参考: Zhou et al., "On the Continuity of Rotation Representations
          in Neural Networks", CVPR 2019.

    Args:
        d6: 6D 旋转表示 [..., 6]。

    Returns:
        旋转矩阵 [..., 3, 3]。
    """
    a1, a2 = d6[..., :3], d6[..., 3:]
    b1 = F.normalize(a1, dim=-1)
    b2 = a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1
    b2 = F.normalize(b2, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-2)


def matrix_to_rotation_6d(matrix: Tensor) -> Tensor:
    """将旋转矩阵转换为 6D 旋转表示。

    这是 rotation_6d_to_matrix 的逆操作。

    Args:
        matrix: 旋转矩阵 [..., 3, 3]。

    Returns:
        6D 旋转表示 [..., 6]。
    """
    return torch.cat([matrix[..., 0, :], matrix[..., 1, :]], dim=-1)


# ============================================================================
# 轴角表示
# ============================================================================


def axis_angle_to_matrix(axis_angle: Tensor) -> Tensor:
    """将轴角向量转换为旋转矩阵（Rodrigues 公式）。

    Args:
        axis_angle: 轴角向量 [..., 3]，方向为旋转轴，长度为旋转角度（弧度）。

    Returns:
        旋转矩阵 [..., 3, 3]。
    """
    angle = torch.norm(axis_angle, p=2, dim=-1, keepdim=True)
    small = angle.abs() < 1e-8
    angle_safe = torch.where(small, torch.ones_like(angle), angle)

    # 归一化轴
    axis = axis_angle / angle_safe
    axis = torch.where(small.expand_as(axis), torch.zeros_like(axis), axis)

    # 提取分量
    kx, ky, kz = axis.unbind(dim=-1)

    # 构建斜对称矩阵 K
    zeros = torch.zeros_like(kx)
    K = torch.stack(
        [
            torch.stack([zeros, -kz, ky], dim=-1),
            torch.stack([kz, zeros, -kx], dim=-1),
            torch.stack([-ky, kx, zeros], dim=-1),
        ],
        dim=-2,
    )  # [..., 3, 3]

    # Rodrigues: R = I + sin(θ) * K + (1 - cos(θ)) * K^2
    cos_angle = torch.cos(angle).unsqueeze(-1)  # [..., 1, 1]
    sin_angle = torch.sin(angle).unsqueeze(-1)

    I = torch.eye(3, dtype=axis_angle.dtype, device=axis_angle.device)
    I = I.expand(axis_angle.shape[:-1] + (3, 3))

    R = I + sin_angle * K + (1 - cos_angle) * (K @ K)

    return R


def matrix_to_axis_angle(matrix: Tensor) -> Tensor:
    """将旋转矩阵转换为轴角向量。

    Args:
        matrix: 旋转矩阵 [..., 3, 3]。

    Returns:
        轴角向量 [..., 3]。
    """
    quat = rotation_matrix_to_quaternion(matrix)
    return quaternion_to_axis_angle(quat)


def quaternion_to_axis_angle(quat: Tensor) -> Tensor:
    """将四元数转换为轴角向量。

    Args:
        quat: 四元数 [..., 4]，格式 [w, x, y, z]。

    Returns:
        轴角向量 [..., 3]。
    """
    # 标准化
    quat = normalize_quaternion(quat)

    # 提取分量: [w, x, y, z]
    w, xyz = quat[..., 0:1], quat[..., 1:4]

    # 计算角度
    sin_half_angle = torch.norm(xyz, dim=-1, keepdim=True)
    cos_half_angle = w

    # 处理小角度情况
    small = sin_half_angle.abs() < 1e-8
    angle = 2.0 * torch.atan2(sin_half_angle, cos_half_angle)

    # 计算轴
    sin_half_safe = torch.where(small, torch.ones_like(sin_half_angle), sin_half_angle)
    axis = xyz / sin_half_safe
    axis = torch.where(small.expand_as(axis), torch.zeros_like(axis), axis)

    return axis * angle


def axis_angle_to_quaternion(axis_angle: Tensor) -> Tensor:
    """将轴角向量转换为四元数。

    Args:
        axis_angle: 轴角向量 [..., 3]。

    Returns:
        四元数 [..., 4]，格式 [w, x, y, z]。
    """
    angle = torch.norm(axis_angle, p=2, dim=-1, keepdim=True)
    small = angle.abs() < 1e-8
    angle_safe = torch.where(small, torch.ones_like(angle), angle)

    axis = axis_angle / angle_safe
    half_angle = angle / 2.0

    sin_half = torch.sin(half_angle)
    cos_half = torch.cos(half_angle)

    xyz = axis * sin_half
    w = cos_half

    # [w, x, y, z] 格式
    quat = torch.cat([w, xyz], dim=-1)

    # 小角度时返回单位四元数
    identity = torch.zeros_like(quat)
    identity[..., 0] = 1.0  # w = 1
    quat = torch.where(small.expand_as(quat), identity, quat)

    return quat


# ============================================================================
# 四元数运算
# ============================================================================


def quaternion_multiply(q1: Tensor, q2: Tensor) -> Tensor:
    """四元数乘法（Hamilton 乘积）。

    Args:
        q1, q2: 四元数 [..., 4]，格式 [w, x, y, z]。

    Returns:
        乘积 q1 ⊗ q2，格式 [w, x, y, z]。
    """
    w1, x1, y1, z1 = q1.unbind(dim=-1)
    w2, x2, y2, z2 = q2.unbind(dim=-1)

    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2

    return torch.stack([w, x, y, z], dim=-1)


def quaternion_conjugate(quat: Tensor) -> Tensor:
    """四元数共轭。

    Args:
        quat: 四元数 [..., 4]，格式 [w, x, y, z]。

    Returns:
        共轭 [w, -x, -y, -z]。
    """
    return torch.cat([quat[..., 0:1], -quat[..., 1:4]], dim=-1)


def quaternion_apply(quat: Tensor, point: Tensor) -> Tensor:
    """使用四元数旋转点。

    Args:
        quat: 四元数 [..., 4]，格式 [w, x, y, z]。
        point: 点坐标 [..., 3]。

    Returns:
        旋转后的点 [..., 3]。
    """
    # 将点扩展为纯四元数 [0, x, y, z]
    point_quat = torch.cat([torch.zeros_like(point[..., :1]), point], dim=-1)

    # q * p * q^-1
    q_conj = quaternion_conjugate(quat)
    result = quaternion_multiply(quaternion_multiply(quat, point_quat), q_conj)

    return result[..., 1:4]  # 取 xyz 部分


# ============================================================================
# 兼容性接口 (PyTorch3D 格式: [x, y, z, w])
# ============================================================================


def quaternion_wxyz_to_xyzw(quat_wxyz: Tensor) -> Tensor:
    """将 [w, x, y, z] 格式转换为 [x, y, z, w] 格式（PyTorch3D）。"""
    return quat_wxyz[..., [1, 2, 3, 0]]


def quaternion_xyzw_to_wxyz(quat_xyzw: Tensor) -> Tensor:
    """将 [x, y, z, w] 格式转换为 [w, x, y, z] 格式。"""
    return quat_xyzw[..., [3, 0, 1, 2]]


def build_rotation(r: Tensor) -> Tensor:
    """构建旋转矩阵（gaussian-splatting 官方接口）。

    Args:
        r: 四元数 [N, 4]，格式 [w, x, y, z]（gaussian-splatting 格式）。

    Returns:
        旋转矩阵 [N, 3, 3]。
    """
    return quaternion_to_rotation_matrix(r)


# 保持向后兼容的别名
build_rotation_gs = build_rotation
