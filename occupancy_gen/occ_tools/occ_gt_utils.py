import os
import pickle
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
from pyquaternion import Quaternion


# --------------------------------------------------------------------------------------
# 基本配置：体素网格 & 语义 ID 划分
# --------------------------------------------------------------------------------------

# 与可视化代码 `draw_nusc_occupancy_Bev_Front` 一致的体素配置
VOXEL_ORIGIN = np.array([-40.0, -40.0, -1.0], dtype=np.float32)
VOXEL_SIZE = np.array([0.4, 0.4, 0.4], dtype=np.float32)
GRID_SIZE = np.array([200, 200, 16], dtype=np.int32)  # (X, Y, Z)

# nuscenes-occ.yaml 中 16 类语义（0-17）:
#   0: others
#   1: barrier
#   2: bicycle
#   3: bus
#   4: car
#   5: construction_vehicle
#   6: motorcycle
#   7: pedestrian
#   8: traffic_cone
#   9: trailer
#   10: truck
#   11: driveable_surface
#   12: other_flat
#   13: sidewalk
#   14: terrain
#   15: manmade
#   16: vegetation
#   17: empty
#
# 在本项目中，一般约定 17 表示“空/未占据体素”。
EMPTY_LABEL_ID: int = 17

# 这里按“可动体 + 障碍物”为动态；道路 / 地面 / 建筑 / 植被等为静态。
DYNAMIC_LABEL_IDS: Tuple[int, ...] = (
    1,  # barrier
    2,  # bicycle
    3,  # bus
    4,  # car
    5,  # construction_vehicle
    6,  # motorcycle
    7,  # pedestrian
    8,  # traffic_cone
    9,  # trailer
    10,  # truck
)

STATIC_LABEL_IDS: Tuple[int, ...] = (
    11,  # driveable_surface
    12,  # other_flat
    13,  # sidewalk
    14,  # terrain
    15,  # manmade
    16,  # vegetation
)


# --------------------------------------------------------------------------------------
# pkl 场景选择工具函数
# --------------------------------------------------------------------------------------


def select_scene_from_pkl(
    imageset_path: str,
    scene_index: Optional[int] = None,
    scene_name: Optional[str] = None,
) -> Tuple[str, List[Dict]]:
    """从 pkl 中选择一个场景.

    支持两种指定方式:
    1. 按序号: scene_index=0 表示第一个场景, 1 表示第二个场景, 以此类推
    2. 按名称: scene_name="0004" 等价于 "scene-0004"; 如果已经是 "scene-0004" 则直接使用

    当同时给出 scene_index 和 scene_name 时, 优先使用 scene_name.
    当两者都为 None 时, 默认使用 scene_index=0.
    """
    with open(imageset_path, "rb") as f:
        data = pickle.load(f)

    nusc_infos = data["infos"]
    all_scene_names = list(nusc_infos.keys())

    # 优先使用 scene_name
    if scene_name is not None:
        if not scene_name.startswith("scene-"):
            scene_key = f"scene-{scene_name}"
        else:
            scene_key = scene_name
        if scene_key not in nusc_infos:
            raise KeyError(f"scene_name '{scene_key}' not found in pkl infos.")
        return scene_key, nusc_infos[scene_key]

    # 否则使用 scene_index, 默认 0
    if scene_index is None:
        scene_index = 0

    if scene_index < 0 or scene_index >= len(all_scene_names):
        raise IndexError(
            f"scene_index {scene_index} out of range "
            f"(total scenes: {len(all_scene_names)})."
        )

    scene_key = all_scene_names[scene_index]
    return scene_key, nusc_infos[scene_key]


# --------------------------------------------------------------------------------------
# 基本的 GT occ 载入 / 划分 / 融合接口
# --------------------------------------------------------------------------------------


def load_occ_semantics(gts_root: str, scene_name: str, token: str) -> np.ndarray:
    """从 OpenOcc GT 目录读取单帧 occ 语义体素.

    路径约定与 `CustomDataset_Tframe_continuous` 一致:
        {gts_root}/{scene_name}/{token}/labels.npz

    参数
    ----
    gts_root:
        GT occ 根路径 (对应 train / eval 脚本中的 ``gts_path``).
    scene_name:
        场景名称, 来自 pkl 中的 ``scene_names``.
    token:
        该帧的 sample token.

    返回
    ----
    occ_sem: np.ndarray
        形状为 (H, W, Z) = (200, 200, 16) 的 int64 语义体素.
    """
    label_file = os.path.join(gts_root, f"{scene_name}/{token}/labels.npz")
    if not os.path.exists(label_file):
        raise FileNotFoundError(f"labels.npz not found: {label_file}")
    labels = np.load(label_file)
    if "semantics" not in labels:
        raise KeyError(f"'semantics' not in {label_file}")
    occ_sem = labels["semantics"].astype(np.int64)
    return occ_sem


def split_static_and_dynamic(occ_semantics: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """将单帧 3D occ 语义体素拆分为“静态”和“动态”两份.

    - 输入为 0-17 的语义体素 (参见 `nuscenes-occ.yaml` 的 ``labels_16`` 部分)
    - 输出两个体素张量, 形状与输入一致:
        * static_occ: 保留静态 ID (``STATIC_LABEL_IDS``), 其它置为 EMPTY_LABEL_ID
        * dynamic_occ: 保留动态 ID (``DYNAMIC_LABEL_IDS``), 其它置为 EMPTY_LABEL_ID

    这样一帧内就可以直接区分动 / 静, 方便后续做去重 / 融合.
    """
    if occ_semantics.shape != tuple(GRID_SIZE):
        # 只做一个轻量校验, 避免 grid 配置写错
        raise ValueError(
            f"Unexpected occ shape {occ_semantics.shape}, "
            f"expected {tuple(GRID_SIZE)} (X, Y, Z)."
        )

    static_occ = np.full_like(occ_semantics, fill_value=EMPTY_LABEL_ID, dtype=np.int64)
    dynamic_occ = np.full_like(occ_semantics, fill_value=EMPTY_LABEL_ID, dtype=np.int64)

    static_mask = np.isin(occ_semantics, STATIC_LABEL_IDS)
    dynamic_mask = np.isin(occ_semantics, DYNAMIC_LABEL_IDS)

    static_occ[static_mask] = occ_semantics[static_mask]
    dynamic_occ[dynamic_mask] = occ_semantics[dynamic_mask]

    return static_occ, dynamic_occ


def merge_occ_list(occ_list: Iterable[np.ndarray]) -> np.ndarray:
    """将同一帧的多个 occ 体素结果融合到一起, 做基础“去重 + 补全”.

    融合策略 (同一体素位置上):
    1. 如果所有输入都是 EMPTY_LABEL_ID -> 输出仍为 EMPTY_LABEL_ID
    2. 否则:
       - 若有动态标签 (``DYNAMIC_LABEL_IDS``), 以最后出现的动态标签为准
       - 否则, 以最后出现的非空标签为准 (主要用于静态补充)

    这里不区分来源 (例如: 插值 occ / 预测 occ / 不同版本 GT), 仅做语义上的合理合并。
    更高层级的时序 / 世界坐标系拼接, 可以在调用端基于该基础函数继续封装。
    """
    occ_list = list(occ_list)
    if len(occ_list) == 0:
        raise ValueError("merge_occ_list: empty occ_list.")

    merged = np.full_like(occ_list[0], fill_value=EMPTY_LABEL_ID, dtype=np.int64)

    for occ in occ_list:
        if occ.shape != merged.shape:
            raise ValueError(
                f"All occ volumes must have same shape, "
                f"got {occ.shape} vs {merged.shape}."
            )

        # 先更新所有非空体素
        non_empty = occ != EMPTY_LABEL_ID
        merged[non_empty] = occ[non_empty]

        # 对动态体素再做一次覆盖, 保证动态优先 (最后一个来源优先级最高)
        dynamic_mask = np.isin(occ, DYNAMIC_LABEL_IDS)
        merged[dynamic_mask] = occ[dynamic_mask]

    return merged


def merge_static_and_dynamic(static_occ: np.ndarray, dynamic_occ: np.ndarray) -> np.ndarray:
    """将“静态体素”和“动态体素”融合成一份最终 occ.

    默认策略:
    - 先拷贝静态体素
    - 使用动态体素覆盖所有动态位置 (dynamic != EMPTY_LABEL_ID)
    """
    if static_occ.shape != dynamic_occ.shape:
        raise ValueError(
            f"Shape mismatch between static ({static_occ.shape}) and "
            f"dynamic ({dynamic_occ.shape}) occ."
        )

    merged = static_occ.copy()
    dyn_mask = dynamic_occ != EMPTY_LABEL_ID
    merged[dyn_mask] = dynamic_occ[dyn_mask]
    return merged


# --------------------------------------------------------------------------------------
# 坐标转换相关：体素 <-> 自车坐标系下的连续坐标
# (后续可以在此基础上接入 pkl 中的 ego2global 做世界坐标拼接)
# --------------------------------------------------------------------------------------


def voxel_indices_to_ego_points(indices: np.ndarray) -> np.ndarray:
    """将体素索引 (x, y, z) 转为自车/雷达坐标系下的连续 3D 点 (x, y, z).

    约定 (与 `visualize_nuscenes_occupancy.get_grid_coords` 保持一致):
    - occ 体素 shape 为 (X, Y, Z) = (200, 200, 16)
    - 第 0 维为 x 方向索引, 第 1 维为 y 方向索引, 第 2 维为 z 方向索引
    - 体素中心坐标计算:
        x = VOXEL_ORIGIN[0] + (ix + 0.5) * VOXEL_SIZE[0]
        y = VOXEL_ORIGIN[1] + (iy + 0.5) * VOXEL_SIZE[1]
        z = VOXEL_ORIGIN[2] + (iz + 0.5) * VOXEL_SIZE[2]
    """
    if indices.ndim != 2 or indices.shape[1] != 3:
        raise ValueError(f"indices must be (N, 3), got {indices.shape}")

    ix = indices[:, 0].astype(np.float32)
    iy = indices[:, 1].astype(np.float32)
    iz = indices[:, 2].astype(np.float32)

    x = VOXEL_ORIGIN[0] + (ix + 0.5) * VOXEL_SIZE[0]
    y = VOXEL_ORIGIN[1] + (iy + 0.5) * VOXEL_SIZE[1]
    z = VOXEL_ORIGIN[2] + (iz + 0.5) * VOXEL_SIZE[2]

    ego_points = np.stack([x, y, z], axis=-1)
    return ego_points


# --------------------------------------------------------------------------------------
# 自车体素生成 (参考用户给出的 generate_the_ego_car)
# --------------------------------------------------------------------------------------


def generate_ego_car_points() -> np.ndarray:
    """生成自车占据的 3D 点云 (处于自车坐标系下).

    该实现直接参考用户给出的 `generate_the_ego_car` 逻辑,
    只返回 ``ego_point_xyz`` (形状 [N, 3]), 方便上层根据需要写入 occ 体素或可视化。
    """
    ego_range = [-2.0, -1.0, 0.0, 2.0, 1.0, 1.5]  # [xmin, ymin, zmin, xmax, ymax, zmax]
    ego_voxel_size = [0.1, 0.1, 0.1]

    ego_xdim = int((ego_range[3] - ego_range[0]) / ego_voxel_size[0])
    ego_ydim = int((ego_range[4] - ego_range[1]) / ego_voxel_size[1])
    ego_zdim = int((ego_range[5] - ego_range[2]) / ego_voxel_size[2])

    temp_x = np.arange(ego_xdim)
    temp_y = np.arange(ego_ydim)
    temp_z = np.arange(ego_zdim)
    ego_xyz = np.stack(np.meshgrid(temp_y, temp_x, temp_z), axis=-1).reshape(-1, 3)

    ego_point_x = (ego_xyz[:, 0:1] + 0.5) / ego_xdim * (ego_range[3] - ego_range[0]) + ego_range[0]
    ego_point_y = (ego_xyz[:, 1:2] + 0.5) / ego_ydim * (ego_range[4] - ego_range[1]) + ego_range[1]
    ego_point_z = (ego_xyz[:, 2:3] + 0.5) / ego_zdim * (ego_range[5] - ego_range[2]) + ego_range[2]
    ego_point_xyz = np.concatenate((ego_point_y, ego_point_x, ego_point_z), axis=-1)

    return ego_point_xyz


# --------------------------------------------------------------------------------------
# 世界坐标系静态地图构建与回投融合
# --------------------------------------------------------------------------------------


def _build_ego2global_from_info(info: Dict, flatten_roll_pitch: bool = False) -> np.ndarray:
    """从 pkl 中的单帧 info 构造 ego2global 变换矩阵.

    参数
    ----
    flatten_roll_pitch:
        若为 True, 仅保留 ego 的 yaw 角 (去掉 roll/pitch),
        用于减少因车体俯仰导致的“垂直叠厚”现象。
    """
    ego2global_translation = info["ego2global_translation"]
    ego2global_rotation = info["ego2global_rotation"]
    ego2global = np.eye(4, dtype=np.float32)
    ego2global_r = Quaternion(ego2global_rotation).rotation_matrix
    if flatten_roll_pitch:
        yaw = float(np.arctan2(ego2global_r[1, 0], ego2global_r[0, 0]))
        cy = np.cos(yaw)
        sy = np.sin(yaw)
        ego2global[:3, :3] = np.array(
            [[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32
        )
    else:
        ego2global[:3, :3] = ego2global_r
    ego2global[:3, 3] = np.array(ego2global_translation, dtype=np.float32).T

    return ego2global


def _build_lidar2global_from_info(info: Dict, flatten_roll_pitch: bool = False) -> np.ndarray:
    """兼容旧接口：occ 位于 ego 坐标系，返回 ego2global 变换矩阵."""
    return _build_ego2global_from_info(info, flatten_roll_pitch=flatten_roll_pitch)


def _world_points_to_voxel_indices(world_points: np.ndarray, ego2global: np.ndarray) -> np.ndarray:
    """将世界坐标静态点回投到当前帧的 occ 体素索引 (x, y, z).

    参数
    ----
    world_points:
        (N, 3) 的世界坐标点.
    ego2global:
        当前帧的 ego2global 4x4 变换矩阵.
    """
    if world_points.size == 0:
        return np.zeros((0, 3), dtype=np.int64)

    global2ego = np.linalg.inv(ego2global).astype(np.float32)
    pts_homo = np.concatenate([world_points.astype(np.float32), np.ones((world_points.shape[0], 1), dtype=np.float32)], axis=1)
    pts_ego = (global2ego @ pts_homo.T).T[:, :3]

    # 连续坐标 -> voxel 索引 (X, Y, Z)
    ix = np.floor((pts_ego[:, 0] - VOXEL_ORIGIN[0]) / VOXEL_SIZE[0]).astype(np.int64)
    iy = np.floor((pts_ego[:, 1] - VOXEL_ORIGIN[1]) / VOXEL_SIZE[1]).astype(np.int64)
    iz = np.floor((pts_ego[:, 2] - VOXEL_ORIGIN[2]) / VOXEL_SIZE[2]).astype(np.int64)

    X, Y, Z = GRID_SIZE.astype(np.int64)
    valid_mask = (ix >= 0) & (ix < X) & (iy >= 0) & (iy < Y) & (iz >= 0) & (iz < Z)
    ix = ix[valid_mask]
    iy = iy[valid_mask]
    iz = iz[valid_mask]

    indices = np.stack([ix, iy, iz], axis=1)
    return indices


def build_scene_static_map_from_pkl(
    imageset_path: str,
    gts_root: str,
    scene_name: str,
    flatten_roll_pitch: bool = True,
) -> Dict[str, np.ndarray]:
    """基于 pkl + GT occ, 在世界坐标系下构建一个“场景级静态地图”.

    关键策略:
    1. 每帧 occ 先转到世界坐标系, 再量化到统一的“世界体素网格”上。
    2. 量化与去重全部基于整数 voxel index, 避免浮点抖动导致的拼接错位。
    3. 场景原点与尺寸由“世界体素 index”的 min/max 自动决定, 不做范围限制。
    4. 默认去掉 ego roll/pitch, 只保留 yaw, 以减少地图“垂直叠厚”。
    """
    # 1. 基础信息读取
    scene_key, frame_infos = select_scene_from_pkl(
        imageset_path=imageset_path,
        scene_index=None,
        scene_name=scene_name,
    )

    total_frames = len(frame_infos)
    print(f"Building static map for {scene_key}, total frames: {total_frames}")

    # 2. 预先构造每帧的 ego2global, 并做简单的位姿变化检查
    ego2globals: List[np.ndarray] = []
    translations: List[np.ndarray] = []
    for info in frame_infos:
        ego2global = _build_ego2global_from_info(info, flatten_roll_pitch=flatten_roll_pitch)
        ego2globals.append(ego2global)
        translations.append(ego2global[:3, 3].copy())

    if len(translations) > 1:
        trans = np.stack(translations, axis=0)
        deltas = np.linalg.norm(np.diff(trans, axis=0), axis=1)
        if np.nanmax(deltas) < 1e-3:
            print(
                "[Warning] All ego2global translations are nearly identical. "
                "Scene stitching will overlap. Please verify per-frame poses in pkl."
            )

    # 3. 遍历每一帧，投到世界坐标后直接量化到世界 voxel index
    world_indices_list: List[np.ndarray] = []
    world_labels_list: List[np.ndarray] = []

    for idx, info in enumerate(frame_infos):
        token = info["token"]
        if idx % 10 == 0:
            print(f"Processing frame {idx}/{total_frames}...")

        occ_sem = load_occ_semantics(gts_root, scene_key, token)
        static_occ, _ = split_static_and_dynamic(occ_sem)

        ix, iy, iz = np.nonzero(static_occ != EMPTY_LABEL_ID)
        if ix.size == 0:
            continue
        indices = np.stack([ix, iy, iz], axis=1)
        labels = static_occ[ix, iy, iz]

        # Grid Index -> Ego points
        pts_lidar = voxel_indices_to_ego_points(indices)

        # Ego -> World
        ego2global = ego2globals[idx]
        pts_world = (ego2global[:3, :3] @ pts_lidar.T).T + ego2global[:3, 3]

        # 世界体素 index (以 global 原点 0 为参考), 取最近的 voxel center
        world_idx = np.round(pts_world / VOXEL_SIZE[None, :]).astype(np.int64)

        # 帧内去重 (减少后续内存/排序开销)
        if world_idx.shape[0] > 1:
            uniq_idx, uniq_sel = np.unique(world_idx, axis=0, return_index=True)
            world_idx = uniq_idx
            labels = labels[uniq_sel]

        world_indices_list.append(world_idx)
        world_labels_list.append(labels.astype(np.int64))

    if not world_indices_list:
        print("Warning: No static points found in entire scene.")
        return {
            "points_world": np.zeros((0, 3), dtype=np.float32),
            "labels": np.zeros((0,), dtype=np.int64),
            "semantics": np.zeros((1, 1, 1), dtype=np.int64),
            "origin_world": np.zeros(3, dtype=np.float32),
        }

    # 4. 场景级去重 (跨帧) - 默认“后帧覆盖前帧”
    world_idx_all = np.concatenate(world_indices_list, axis=0)
    labels_all = np.concatenate(world_labels_list, axis=0)

    # 反向 unique -> 取“最后出现”的 label
    rev_idx = world_idx_all[::-1]
    _, rev_sel = np.unique(rev_idx, axis=0, return_index=True)
    sel = world_idx_all.shape[0] - 1 - rev_sel

    world_idx_unique = world_idx_all[sel]
    labels_unique = labels_all[sel]

    # 5. 根据 world voxel index 计算场景原点与体素大小
    min_idx = world_idx_unique.min(axis=0)
    max_idx = world_idx_unique.max(axis=0)
    grid_dims = (max_idx - min_idx + 1).astype(np.int64)

    scene_origin_world = min_idx.astype(np.float32) * VOXEL_SIZE
    print(f"Scene Grid Index Range: min {min_idx}, max {max_idx}")
    print(f"Generated Scene Grid Size: {grid_dims}")

    scene_semantics = np.full(tuple(grid_dims), fill_value=EMPTY_LABEL_ID, dtype=np.int64)

    # 将世界 voxel index 平移到 scene grid index
    grid_idx = world_idx_unique - min_idx
    scene_semantics[grid_idx[:, 0], grid_idx[:, 1], grid_idx[:, 2]] = labels_unique

    # 输出的 points_world 使用量化后的 voxel 中心 (与 semantics 完全对齐)
    points_world = (world_idx_unique.astype(np.float32) + 0.5) * VOXEL_SIZE

    return {
        "points_world": points_world,       # [N, 3] 稀疏点云 (中心点)
        "labels": labels_unique,            # [N,] 标签
        "semantics": scene_semantics,       # [Wx, Wy, Wz] 稠密体素
        "origin_world": scene_origin_world, # [3,] 场景原点
    }


def merge_scene_occ_with_static(
    occ_semantics: np.ndarray,
    static_map: Dict[str, np.ndarray],
    ego2global: Optional[np.ndarray] = None,
    **kwargs,
) -> np.ndarray:
    """将场景级世界坐标静态地图, 回投到当前帧的自车系并与该帧 occ 做融合."""
    if ego2global is None:
        ego2global = kwargs.pop("lidar2global", None)
    if ego2global is None:
        raise TypeError("merge_scene_occ_with_static: missing required argument 'ego2global'.")
    if kwargs:
        raise TypeError(f"merge_scene_occ_with_static: unexpected kwargs {sorted(kwargs.keys())}")
    if occ_semantics.shape != tuple(GRID_SIZE):
        raise ValueError(f"Shape mismatch: {occ_semantics.shape} vs {tuple(GRID_SIZE)}")

    static_world_pts = static_map.get("points_world", None)
    static_world_labels = static_map.get("labels", None)
    if static_world_pts is None or static_world_labels is None:
        raise KeyError("static_map must contain 'points_world' and 'labels'.")

    # 1. 当前帧动/静分离
    static_occ_cur, dynamic_occ_cur = split_static_and_dynamic(occ_semantics)

    # 2. 只有当世界地图有点时才进行回投
    if static_world_pts.shape[0] > 0:
        # [修改] 使用 KDTree 或者简单的距离计算来做最近邻匹配太慢且可能不准
        # 这里使用“逆向查表法”的变体：
        # 我们不把整个世界地图投射过来（因为世界地图太大），
        # 而是把当前帧的所有 VOXEL 中心投射到世界坐标，去查它们是否在 static_map 里。
        
        # A. 准备查询库 (World Points -> Label)
        # 使用整型坐标作为 Key (0.4m 量化)
        world_grid_indices = np.round(static_world_pts / VOXEL_SIZE).astype(np.int64)
        
        #以此构建一个快速查找表: (x,y,z) -> label
        # 使用 Python dict，虽然有开销但对于稀疏数据比构建 huge dense grid 可靠
        # 这里假设 world_pts 已经去重过
        world_lookup = {
            tuple(idx): lbl 
            for idx, lbl in zip(world_grid_indices, static_world_labels)
        }

        # B. 生成当前帧所有体素的世界坐标
        # 仅处理 static_occ_cur 中是 EMPTY 或者 已经是 STATIC 的位置
        # (即我们希望用世界地图增强的地方)
        # 动态物体的位置不需要查，因为会被动态层覆盖
        
        # 我们可以遍历当前帧所有坐标? 不，太慢 (200x200x16 = 640k).
        # 我们只关心: 
        # 1. 当前帧认为是空，但世界地图说是静态 (补全)
        # 2. 当前帧认为是静态，世界地图也是静态 (修正/增强)
        # 因此，我们需要遍历的是“可能被占据”的空间。
        # 既然是补全，我们无法预知哪些空位应该是墙。
        # 考虑到性能和正确性，我们可以反过来：
        # 将 World Points 裁剪到当前帧的视锥范围内，然后直接填入。
        
        # --- 优化的回投逻辑 ---
        
        # 1. 计算当前帧的 World Bounding Box (近似)
        # 只要变换 Grid 的 8 个角点即可
        corners = np.array([
            [0, 0, 0], [GRID_SIZE[0], 0, 0], [0, GRID_SIZE[1], 0], [GRID_SIZE[0], GRID_SIZE[1], 0],
            [0, 0, GRID_SIZE[2]], [GRID_SIZE[0], 0, GRID_SIZE[2]], [0, GRID_SIZE[1], GRID_SIZE[2]], [GRID_SIZE[0], GRID_SIZE[1], GRID_SIZE[2]]
        ])
        corners_ego = voxel_indices_to_ego_points(corners)
        corners_homo = np.concatenate([corners_ego, np.ones((8, 1))], axis=1)
        corners_world = (ego2global @ corners_homo.T).T[:, :3]
        
        min_w = corners_world.min(axis=0) - 1.0 # Buffer
        max_w = corners_world.max(axis=0) + 1.0
        
        # 2. 粗筛：只保留 BBox 内的世界点
        mask_x = (static_world_pts[:, 0] >= min_w[0]) & (static_world_pts[:, 0] <= max_w[0])
        mask_y = (static_world_pts[:, 1] >= min_w[1]) & (static_world_pts[:, 1] <= max_w[1])
        mask_z = (static_world_pts[:, 2] >= min_w[2]) & (static_world_pts[:, 2] <= max_w[2])
        mask = mask_x & mask_y & mask_z
        
        relevant_pts = static_world_pts[mask]
        relevant_labels = static_world_labels[mask]

        if relevant_pts.shape[0] > 0:
            # 3. 将这些相关的世界点投回当前帧 Grid Index
            relevant_indices = _world_points_to_voxel_indices(relevant_pts, ego2global)
            
            # 4. 填入 static_occ_cur
            # 注意：_world_points_to_voxel_indices 内部已经过滤了出界的点
            if relevant_indices.shape[0] > 0:
                # 对应的标签 (需要与 indices 对齐，_world_points_to_voxel_indices 内部做了 valid_mask 筛选，
                # 所以我们得手动重做一次 valid_mask 逻辑以对齐 labels，或者修改 _world_points_to_voxel_indices 返回 mask)
                # 为保持函数签名不变，这里手动重算一次 index 逻辑:
                
                global2ego = np.linalg.inv(ego2global).astype(np.float32)
                pts_homo = np.concatenate([relevant_pts, np.ones((len(relevant_pts), 1))], axis=1)
                pts_ego = (global2ego @ pts_homo.T).T[:, :3]
                
                ix = np.floor((pts_ego[:, 0] - VOXEL_ORIGIN[0]) / VOXEL_SIZE[0]).astype(np.int64)
                iy = np.floor((pts_ego[:, 1] - VOXEL_ORIGIN[1]) / VOXEL_SIZE[1]).astype(np.int64)
                iz = np.floor((pts_ego[:, 2] - VOXEL_ORIGIN[2]) / VOXEL_SIZE[2]).astype(np.int64)
                
                X, Y, Z = GRID_SIZE
                valid = (ix >= 0) & (ix < X) & (iy >= 0) & (iy < Y) & (iz >= 0) & (iz < Z)
                
                ix = ix[valid]
                iy = iy[valid]
                iz = iz[valid]
                lbls = relevant_labels[valid]
                
                # 直接覆盖：世界地图是真值并集，优先级应当高于当前帧的"空"
                # 如果当前帧是静态，也用世界地图覆盖(因为世界地图是多帧融合的，通常更准)
                # 唯一不动的是动态物体(在下一步融合)
                static_occ_cur[ix, iy, iz] = lbls

    # 3. 与当前帧动态体素做最终融合 (动态优先)
    fused_occ = merge_static_and_dynamic(static_occ_cur, dynamic_occ_cur)
    return fused_occ


__all__ = [
    "VOXEL_ORIGIN",
    "VOXEL_SIZE",
    "GRID_SIZE",
    "EMPTY_LABEL_ID",
    "DYNAMIC_LABEL_IDS",
    "STATIC_LABEL_IDS",
    "select_scene_from_pkl",
    "load_occ_semantics",
    "split_static_and_dynamic",
    "merge_occ_list",
    "merge_static_and_dynamic",
    "voxel_indices_to_ego_points",
    "generate_ego_car_points",
    "build_scene_static_map_from_pkl",
    "merge_scene_occ_with_static",
]
