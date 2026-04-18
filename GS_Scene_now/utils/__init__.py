"""工具函数模块。

提供旋转、几何、Gaussian Splatting 相关的数学工具。

参考实现：
- PyTorch3D (旋转转换)
- gaussian-splatting (协方差构建)
- dggt (几何工具)

四元数格式约定：**[w, x, y, z]** (scalar-first)
这与以下库/框架保持一致：
- gaussian-splatting 官方
- nuScenes / pyquaternion
- gs_render
"""

from .aggregator import (
    GlobalSceneManager,
    SceneAggregator,
    compute_lifespan_loss,
    is_static_semantic,
    recency_opacity_decay,
    temporal_opacity_decay,
)
from .global_occ_map import GlobalOccMap
from .geometry import (
    axis_angle_to_matrix,
    build_covariance_matrix,
    compose_transforms,
    depth_to_cam_coords,
    depth_to_world_coords,
    get_plucker_rays,
    get_projection_matrix,
    inverse_sigmoid,
    invert_transform,
    matrix_to_rotation_6d,
    points_camera_to_world,
    points_ego_to_world,
    points_world_to_camera,
    points_world_to_ego,
    quat_ego_to_world,
    quat_world_to_ego,
    quaternion_to_rotation_matrix,
    rotation_6d_to_matrix,
    rotation_matrix_to_quaternion,
    transform_coordinates,
    world2cam_from_e2c,
    world2ego_from_ego2global,
)
from .gs import (
    build_scaling_rotation,
    strip_lowerdiag,
    strip_symmetric,
)
from .metrics import ValidationMetrics
from .result_export import ValidationResultExporter
from .pose_enc import get_positional_encoding
from .rotation import (
    axis_angle_to_quaternion,
    build_rotation,
    build_rotation_gs,
    matrix_to_axis_angle,
    normalize_quaternion,
    quaternion_apply,
    quaternion_conjugate,
    quaternion_multiply,
    quaternion_to_axis_angle,
    quaternion_wxyz_to_xyzw,
    quaternion_xyzw_to_wxyz,
    standardize_quaternion,
)
from .training_checkpoint import (
    load_training_checkpoint,
    resolve_resume_path,
    save_training_checkpoint,
)
from .training_logging import (
    ScalarWriter,
    extract_scalar_log_dict,
    summarize_step_log,
)

__all__ = [
    # 旋转
    "rotation_6d_to_matrix",
    "matrix_to_rotation_6d",
    "quaternion_to_rotation_matrix",
    "rotation_matrix_to_quaternion",
    "axis_angle_to_matrix",
    "matrix_to_axis_angle",
    "axis_angle_to_quaternion",
    "quaternion_to_axis_angle",
    "quaternion_multiply",
    "quaternion_conjugate",
    "quaternion_apply",
    "normalize_quaternion",
    "standardize_quaternion",
    "quaternion_wxyz_to_xyzw",
    "quaternion_xyzw_to_wxyz",
    "build_rotation",
    "build_rotation_gs",
    # 几何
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
    # Gaussian Splatting
    "build_scaling_rotation",
    "strip_lowerdiag",
    "strip_symmetric",
    # 位置编码
    "get_positional_encoding",
    # 聚合器
    "GlobalSceneManager",
    "SceneAggregator",
    "compute_lifespan_loss",
    "temporal_opacity_decay",
    "recency_opacity_decay",
    "is_static_semantic",
    # 全局 OCC 地图
    "GlobalOccMap",
    # 训练工具
    "save_training_checkpoint",
    "resolve_resume_path",
    "load_training_checkpoint",
    "ScalarWriter",
    "extract_scalar_log_dict",
    "summarize_step_log",
    "ValidationMetrics",
    "ValidationResultExporter",
]
