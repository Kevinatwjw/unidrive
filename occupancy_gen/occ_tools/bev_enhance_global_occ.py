"""
BEV 增强全局 Occ 地图模块

功能：将单帧的 BEV layout 对齐到场景级全局 occ 地图中对应帧的位置，进行语义增强。

关键逻辑：
1. 场景级全局 occ 是在世界坐标系下的，原点为 scene_origin_world
2. 每一帧的 occ 是在 ego 坐标系下的（范围：VOXEL_ORIGIN 到 VOXEL_ORIGIN + VOXEL_SIZE * GRID_SIZE）
3. 需要将当前帧的 ego 坐标系范围映射到全局 occ 中的对应位置
4. 加载当前帧的 BEV layout，旋转对齐后，在全局 occ 的对应位置应用增强
"""

from typing import Dict, Optional, Tuple
import numpy as np
import torch
import cv2

from .occ_gt_utils import (
    VOXEL_ORIGIN,
    VOXEL_SIZE,
    GRID_SIZE,
    EMPTY_LABEL_ID,
    voxel_indices_to_ego_points,
)
from occupancy_gen.visualize_nuscenes_occupancy import load_occ_layout, replace_occ_grid_with_bev


def _ego_grid_to_world_indices(
    ego2global: np.ndarray,
    scene_origin_world: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    计算当前帧的 ego grid 在全局 occ 中的世界体素索引范围。
    
    Args:
        ego2global: 当前帧的 ego2global 变换矩阵 [4, 4]
        scene_origin_world: 全局 occ 的世界坐标系原点 [3]
        
    Returns:
        world_indices_min: 当前帧在全局 occ 中的最小世界体素索引 [3]
        world_indices_max: 当前帧在全局 occ 中的最大世界体素索引 [3]
    """
    # 当前帧 ego grid 的边界（ego 坐标系）
    ego_min = VOXEL_ORIGIN
    ego_max = VOXEL_ORIGIN + VOXEL_SIZE * GRID_SIZE
    
    # 构建 ego grid 的 8 个角点
    ego_corners = np.array([
        [ego_min[0], ego_min[1], ego_min[2]],
        [ego_max[0], ego_min[1], ego_min[2]],
        [ego_min[0], ego_max[1], ego_min[2]],
        [ego_max[0], ego_max[1], ego_min[2]],
        [ego_min[0], ego_min[1], ego_max[2]],
        [ego_max[0], ego_min[1], ego_max[2]],
        [ego_min[0], ego_max[1], ego_max[2]],
        [ego_max[0], ego_max[1], ego_max[2]],
    ], dtype=np.float32)
    
    # 转换到世界坐标系
    ego_corners_homo = np.concatenate([ego_corners, np.ones((8, 1), dtype=np.float32)], axis=1)
    world_corners = (ego2global[:3, :3] @ ego_corners_homo[:, :3].T).T + ego2global[:3, 3]
    
    # 计算世界体素索引
    world_indices = np.round(world_corners / VOXEL_SIZE[None, :]).astype(np.int64)
    
    world_indices_min = world_indices.min(axis=0)
    world_indices_max = world_indices.max(axis=0)
    
    return world_indices_min, world_indices_max


def _world_indices_to_scene_grid_indices(
    world_indices: np.ndarray,
    scene_origin_world: np.ndarray,
) -> np.ndarray:
    """
    将世界体素索引转换为场景网格索引。
    
    Args:
        world_indices: 世界体素索引 [N, 3]
        scene_origin_world: 场景原点（世界坐标）[3]
        
    Returns:
        scene_grid_indices: 场景网格索引 [N, 3]
    """
    # 计算场景原点的世界体素索引
    scene_origin_idx = np.round(scene_origin_world / VOXEL_SIZE).astype(np.int64)
    
    # 转换为场景网格索引（相对于场景原点）
    scene_grid_indices = world_indices - scene_origin_idx
    
    return scene_grid_indices


def enhance_global_occ_with_bev(
    global_occ_semantics: np.ndarray,
    scene_origin_world: np.ndarray,
    frame_token: str,
    ego2global: np.ndarray,
    bev_layout_path: str,
    bev_replace_idx: Optional[list] = None,
    occ_replace_new_idx: Optional[list] = None,
) -> np.ndarray:
    """
    将当前帧的 BEV layout 对齐到全局 occ 地图中对应帧的位置，进行语义增强。
    
    关键逻辑：
    1. 计算当前帧的 ego grid 在全局 occ 中的位置（世界体素索引范围）
    2. 将全局 occ 中对应区域的体素投影回 ego 坐标系，构建临时的 ego grid
    3. 在临时 ego grid 上应用 BEV 增强
    4. 将增强后的 ego grid 投影回全局 occ 的对应位置
    
    Args:
        global_occ_semantics: 场景级全局 occ 语义网格 [Wx, Wy, Wz]，世界坐标系
        scene_origin_world: 全局 occ 的世界坐标系原点 [3]
        frame_token: 当前帧的 token
        ego2global: 当前帧的 ego2global 变换矩阵 [4, 4]
        bev_layout_path: BEV layout 文件的基础路径（目录）
        bev_replace_idx: BEV 中要替换的图层索引（默认 [1, 5, 6]）
        occ_replace_new_idx: 替换后的新语义索引（默认 [17, 18, 19]）
        
    Returns:
        enhanced_global_occ: 增强后的全局 occ 语义网格
    """
    import os
    
    # 1. 加载当前帧的 BEV layout
    layout_file_path = os.path.join(bev_layout_path, frame_token + ".npz")
    if not os.path.exists(layout_file_path):
        # BEV layout 文件不存在，返回原样
        return global_occ_semantics.copy()
    
    try:
        bev_layout = load_occ_layout(layout_file_path)
    except Exception as exc:
        print(f"[Warning] Failed to load BEV layout from {layout_file_path}: {exc}")
        return global_occ_semantics.copy()
    
    # 2. 旋转 BEV layout 以对齐坐标系（与 render_eval_condition_gussian.py 一致）
    bev_layout_rotated = torch.from_numpy(bev_layout.astype(np.float64))
    bev_layout_rotated = torch.rot90(bev_layout_rotated, k=3, dims=(1, 2))
    bev_layout_rotated = bev_layout_rotated.numpy()
    
    # 3. 计算当前帧的 ego grid 在全局 occ 中的位置范围
    world_idx_min, world_idx_max = _ego_grid_to_world_indices(ego2global, scene_origin_world)
    
    # 转换为场景网格索引
    scene_idx_min = _world_indices_to_scene_grid_indices(world_idx_min.reshape(1, 3), scene_origin_world)[0]
    scene_idx_max = _world_indices_to_scene_grid_indices(world_idx_max.reshape(1, 3), scene_origin_world)[0]
    
    # 检查边界
    scene_shape = np.array(global_occ_semantics.shape)
    scene_idx_min_clipped = np.maximum(scene_idx_min, 0)
    scene_idx_max_clipped = np.minimum(scene_idx_max + 1, scene_shape)
    
    # 如果范围太小或超出边界，跳过
    if np.any(scene_idx_min_clipped >= scene_shape) or np.any(scene_idx_max_clipped <= 0):
        return global_occ_semantics.copy()
    
    # 4. 创建临时的 ego grid（GRID_SIZE），用于应用 BEV 增强
    temp_ego_grid = np.full(tuple(GRID_SIZE), fill_value=EMPTY_LABEL_ID, dtype=global_occ_semantics.dtype)
    
    # 5. 将全局 occ 中对应帧的区域投影回 ego 坐标系，填充到临时 grid（向量化操作）
    # 生成所有 ego grid 体素索引
    ix_grid, iy_grid, iz_grid = np.meshgrid(
        np.arange(GRID_SIZE[0], dtype=np.int64),
        np.arange(GRID_SIZE[1], dtype=np.int64),
        np.arange(GRID_SIZE[2], dtype=np.int64),
        indexing='ij'
    )
    ego_indices_all = np.stack([ix_grid.flatten(), iy_grid.flatten(), iz_grid.flatten()], axis=1)
    
    # ego grid 索引 -> ego 坐标（向量化）
    ego_points_all = voxel_indices_to_ego_points(ego_indices_all)
    
    # ego 坐标 -> 世界坐标（向量化）
    world_points_all = (ego2global[:3, :3] @ ego_points_all.T).T + ego2global[:3, 3]
    
    # 世界坐标 -> 世界体素索引（向量化）
    world_indices_all = np.round(world_points_all / VOXEL_SIZE[None, :]).astype(np.int64)
    
    # 世界体素索引 -> 场景网格索引（向量化）
    scene_indices_all = _world_indices_to_scene_grid_indices(world_indices_all, scene_origin_world)
    
    # 检查是否在全局 occ 范围内（向量化）
    valid_mask = np.all((scene_indices_all >= 0) & (scene_indices_all < scene_shape[None, :]), axis=1)
    
    # 填充临时 grid（只填充有效的体素）
    if np.any(valid_mask):
        valid_scene_indices = scene_indices_all[valid_mask]
        valid_ego_indices = ego_indices_all[valid_mask]
        
        # 从全局 occ 中提取值
        temp_ego_grid[valid_ego_indices[:, 0], valid_ego_indices[:, 1], valid_ego_indices[:, 2]] = \
            global_occ_semantics[valid_scene_indices[:, 0], valid_scene_indices[:, 1], valid_scene_indices[:, 2]]
    
    # 6. 在临时 ego grid 上应用 BEV 增强
    temp_ego_grid_enhanced = replace_occ_grid_with_bev(
        temp_ego_grid,
        bev_layout_rotated,
        bev_replace_idx=bev_replace_idx,
        occ_replace_new_idx=occ_replace_new_idx,
    )
    
    # 7. 将增强后的 ego grid 投影回全局 occ 的对应位置（向量化）
    enhanced_global_occ = global_occ_semantics.copy()
    
    # 找出发生变化的体素（非空且与原来不同）
    changed_mask = (temp_ego_grid_enhanced != EMPTY_LABEL_ID) & (temp_ego_grid_enhanced != temp_ego_grid)
    
    if np.any(changed_mask):
        # 获取所有变化的体素索引
        changed_mask_flat = changed_mask.flatten()
        changed_ego_indices = ego_indices_all[changed_mask_flat]
        changed_labels = temp_ego_grid_enhanced.flatten()[changed_mask_flat]
        
        # ego grid 索引 -> ego 坐标（向量化）
        changed_ego_points = voxel_indices_to_ego_points(changed_ego_indices)
        
        # ego 坐标 -> 世界坐标（向量化）
        changed_world_points = (ego2global[:3, :3] @ changed_ego_points.T).T + ego2global[:3, 3]
        
        # 世界坐标 -> 世界体素索引（向量化）
        changed_world_indices = np.round(changed_world_points / VOXEL_SIZE[None, :]).astype(np.int64)
        
        # 世界体素索引 -> 场景网格索引（向量化）
        changed_scene_indices = _world_indices_to_scene_grid_indices(changed_world_indices, scene_origin_world)
        
        # 检查是否在全局 occ 范围内（向量化）
        changed_valid_mask = np.all((changed_scene_indices >= 0) & (changed_scene_indices < scene_shape[None, :]), axis=1)
        
        # 更新全局 occ（只更新有效的体素）
        if np.any(changed_valid_mask):
            valid_changed_scene_indices = changed_scene_indices[changed_valid_mask]
            valid_changed_labels = changed_labels[changed_valid_mask]
            
            enhanced_global_occ[valid_changed_scene_indices[:, 0], valid_changed_scene_indices[:, 1], valid_changed_scene_indices[:, 2]] = \
                valid_changed_labels
    
    return enhanced_global_occ


def enhance_global_occ_with_bev_batch(
    global_occ_semantics: np.ndarray,
    scene_origin_world: np.ndarray,
    frame_infos: list,
    ego2globals: list,
    bev_layout_path: str,
    bev_replace_idx: Optional[list] = None,
    occ_replace_new_idx: Optional[list] = None,
    progress: bool = True,
) -> np.ndarray:
    """
    批量对全局 occ 地图应用 BEV 增强（处理多帧）。
    
    Args:
        global_occ_semantics: 场景级全局 occ 语义网格 [Wx, Wy, Wz]
        scene_origin_world: 全局 occ 的世界坐标系原点 [3]
        frame_infos: 帧信息列表，每个元素包含 "token" 字段
        ego2globals: 每帧的 ego2global 变换矩阵列表
        bev_layout_path: BEV layout 文件的基础路径（目录）
        bev_replace_idx: BEV 中要替换的图层索引（默认 [1, 5, 6]）
        occ_replace_new_idx: 替换后的新语义索引（默认 [17, 18, 19]）
        progress: 是否显示进度条
        
    Returns:
        enhanced_global_occ: 增强后的全局 occ 语义网格
    """
    from tqdm import tqdm
    
    enhanced_global_occ = global_occ_semantics.copy()
    
    iterator = tqdm(enumerate(zip(frame_infos, ego2globals)), total=len(frame_infos)) if progress else enumerate(zip(frame_infos, ego2globals))
    
    for idx, (info, ego2global) in iterator:
        frame_token = info["token"]
        
        enhanced_global_occ = enhance_global_occ_with_bev(
            global_occ_semantics=enhanced_global_occ,
            scene_origin_world=scene_origin_world,
            frame_token=frame_token,
            ego2global=ego2global,
            bev_layout_path=bev_layout_path,
            bev_replace_idx=bev_replace_idx,
            occ_replace_new_idx=occ_replace_new_idx,
        )
    
    return enhanced_global_occ
