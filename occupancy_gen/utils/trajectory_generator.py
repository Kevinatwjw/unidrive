# Camera pose manipulation and trajectory generation.
import os
import torch
import numpy as np
from typing import Dict
from scipy.spatial.transform import Slerp
from scipy.spatial.transform import Rotation as R
from pyquaternion import Quaternion
from .safety_check import NuScenesSafetyAssessor

# 相机名称常量
CAM_NAMES = [
    'CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT', 
    'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT'
]

# 简单 Box 类 (用于数据传递)
class SimpleBox:
    def __init__(self, center, wlh, orientation, velocity=None, name=None):
        self.center = center       # [x, y, z] (Global)
        self.wlh = wlh             # [width, length, height] (注: 保持原始数据顺序)
        self.orientation = orientation # Quaternion (Global)
        self.velocity = velocity   # [vx, vy] (Global)
        self.name = name

# --- [新增] 核心函数 1：数据准备  ---
def prepare_input_for_scene(dataset, scene_indices):
    """
    将 Dataset 中的原始数据转换为 NTGM 所需的 World 坐标系格式。
    解决了尺寸顺序 [w,l,h] 和角度变换 (-rot-pi/2) 的问题。
    """
    per_cam_poses = {i: [] for i in range(len(CAM_NAMES))}
    gt_boxes_seq = []
    
    for idx in scene_indices:
        # 直接读取 info，速度最快
        info = dataset.nusc_infos[idx]
        
        # 1. 构建 Ego -> Global 变换 (Sample 主时间)
        ego2global_t = np.array(info['ego2global_translation'])
        ego2global_r = Quaternion(info['ego2global_rotation']).rotation_matrix
        M_ego2global = np.eye(4)
        M_ego2global[:3, :3] = ego2global_r
        M_ego2global[:3, 3] = ego2global_t
        
        # 2. 计算各相机 Global Pose (优先使用相机自身的时间戳位姿)
        for cam_id, cam_name in enumerate(CAM_NAMES):
            cam_info = info['cams'][cam_name]
            
            # 优先使用相机自带的 ego2global 以消除时间同步误差
            if 'ego2global_translation' in cam_info:
                c_t = np.array(cam_info['ego2global_translation'])
                c_r = Quaternion(cam_info['ego2global_rotation']).rotation_matrix
                M_c_ego = np.eye(4)
                M_c_ego[:3, :3] = c_r
                M_c_ego[:3, 3] = c_t
            else:
                M_c_ego = M_ego2global # 回退
            
            cam2ego_t = np.array(cam_info['sensor2ego_translation'])
            cam2ego_r = Quaternion(cam_info['sensor2ego_rotation']).rotation_matrix
            M_cam2ego = np.eye(4)
            M_cam2ego[:3, :3] = cam2ego_r
            M_cam2ego[:3, 3] = cam2ego_t
            
            # Global_Cam = Global_Ego * Ego_Cam
            M_cam2global = np.matmul(M_c_ego, M_cam2ego)
            per_cam_poses[cam_id].append(torch.from_numpy(M_cam2global).float())
            
        # 3. 提取并转换 GT Boxes (LiDAR -> Global)
        lidar2ego_t = np.array(info['lidar2ego_translation'])
        lidar2ego_r = Quaternion(info['lidar2ego_rotation']).rotation_matrix
        M_lidar2ego = np.eye(4)
        M_lidar2ego[:3, :3] = lidar2ego_r
        M_lidar2ego[:3, 3] = lidar2ego_t
        
        # 始终使用 Sample 主时间的 Pose 来转换 Box
        M_lidar2global = np.matmul(M_ego2global, M_lidar2ego)
        
        gt_boxes_lidar = info['gt_boxes']
        gt_vel_lidar = info.get('gt_velocity', np.zeros((len(gt_boxes_lidar), 2)))
        gt_vel_lidar = np.nan_to_num(gt_vel_lidar, nan=0.0)
        gt_names = info['gt_names']
        
        current_frame_boxes = []
        for i in range(len(gt_boxes_lidar)):
            box_raw = gt_boxes_lidar[i] # [x, y, z, w, l, h, yaw]
            l_pos = box_raw[:3]
            
            # 尺寸顺序: pkl 中 gt_boxes[3:6] 是 [width, length, height]
            width = box_raw[3]
            length = box_raw[4]
            height = box_raw[5]
            
            # 角度还原: pkl 中存储的是 -yaw - pi/2
            yaw_pkl = box_raw[6]
            l_yaw = -yaw_pkl - np.pi / 2

            # --- 转换到 Global ---
            # 1. Position
            g_pos = np.dot(M_lidar2global[:3, :3], l_pos) + M_lidar2global[:3, 3]
            
            # 2. Velocity (Vector Rotate)
            v_vec = np.array([gt_vel_lidar[i][0], gt_vel_lidar[i][1], 0])
            g_vel = np.dot(M_lidar2global[:3, :3], v_vec)[:2]
            
            # 3. Orientation
            # 计算 LiDAR -> Global 的旋转角增量
            v_ref = np.array([1, 0, 0])
            v_ref_g = np.dot(M_lidar2global[:3, :3], v_ref)
            yaw_l2g = np.arctan2(v_ref_g[1], v_ref_g[0])
            
            quat = Quaternion(axis=[0, 0, 1], radians=l_yaw + yaw_l2g)
            
            box = SimpleBox(
                center=g_pos,
                wlh=[width, length, height], # 保持 [w, l, h] 顺序传给 SafetyCheck
                orientation=quat,
                velocity=g_vel,
                name=gt_names[i]
            )
            current_frame_boxes.append(box)
        gt_boxes_seq.append(current_frame_boxes)
        
    # Stack Poses
    for k in per_cam_poses:
        per_cam_poses[k] = torch.stack(per_cam_poses[k])
        
    return per_cam_poses, gt_boxes_seq

def interpolate_poses(key_poses: torch.Tensor, target_frames: int) -> torch.Tensor:
    """
    功能：对关键相机位姿进行插值，生成平滑的轨迹。
    
    参数:
        key_poses (torch.Tensor): 形状为 (N, 4, 4) 的张量，包含 N 个关键帧的相机位姿矩阵。
                                  每个 4x4 矩阵由左上角 3x3 旋转矩阵 R 和右上角 3x1 平移向量 t 组成。
        target_frames (int): 目标生成的总帧数。
    
    返回:
        torch.Tensor: 插值后的位姿张量，形状为 (target_frames, 4, 4)。

    Interpolate between key poses to generate a smooth trajectory.
    
    Args:
        key_poses (torch.Tensor): Tensor of shape (N, 4, 4) containing key camera poses.
        target_frames (int): Number of frames to interpolate.
    
    Returns:
        torch.Tensor: Interpolated poses of shape (target_frames, 4, 4).
    """
    # 记录输入张量所在的设备（CPU或GPU），以便最后返回时保持一致
    device = key_poses.device
    # 转换为 NumPy 数组以使用 SciPy 和 NumPy 函数
    key_poses = key_poses.cpu().numpy()
    
    # 1. 分离平移向量 (Translation) 和 旋转矩阵 (Rotation)
    # Separate translation and rotation
    # key_poses[:, :3, 3] 获取所有帧的平移部分 [x, y, z]，形状 (N, 3)
    translations = key_poses[:, :3, 3]
    # key_poses[:, :3, :3] 获取所有帧的旋转部分 R，形状 (N, 3, 3)
    rotations = key_poses[:, :3, :3]
    
    # Create time array
    # 2. 创建时间轴
    # 原始时间点：假设 N 个关键帧在时间轴 [0, 1] 上均匀分布
    times = np.linspace(0, 1, len(key_poses))
    # 目标时间点：将时间轴 [0, 1] 细分为 target_frames 个点
    target_times = np.linspace(0, 1, target_frames)
    
    # Interpolate translations
    # 3. 平移插值 (Translation Interpolation)
    # 对 x, y, z 三个坐标分别进行一维线性插值 (np.interp)
    # np.stack 将三个插值结果在最后一个维度堆叠，恢复 (target_frames, 3) 的形状
    interp_translations = np.stack([
        np.interp(target_times, times, translations[:, i])
        for i in range(3)
    ], axis=-1)
    
    # Interpolate rotations using Slerp
    # 4. 旋转插值 (Rotation Interpolation)
    # 将旋转矩阵转换为 SciPy 的 Rotation 对象
    key_rots = R.from_matrix(rotations)
    # 初始化 Slerp 插值器，基于原始时间点 times 和关键旋转 key_rots
    slerp = Slerp(times, key_rots)
    # 计算目标时间点 target_times 对应的旋转，并转回矩阵形式
    interp_rotations = slerp(target_times).as_matrix()
    
    # Combine interpolated translations and rotations
    # 5. 组合结果
    # 初始化单位矩阵，形状 (target_frames, 4, 4)
    interp_poses = np.eye(4)[None].repeat(target_frames, axis=0)
    # 填入插值后的旋转矩阵 (左上角 3x3)
    interp_poses[:, :3, :3] = interp_rotations
    # 填入插值后的平移向量 (右上角 3x1)
    interp_poses[:, :3, 3] = interp_translations
    
    # 转换回 PyTorch Tensor 并放回原设备
    return torch.tensor(interp_poses, dtype=torch.float32, device=device)

def look_at_rotation(direction: torch.Tensor, up: torch.Tensor = torch.tensor([0., 0., 1.])) -> torch.Tensor:
    """
    功能：计算一个旋转矩阵，使得相机看向特定方向。
    这是图形学中经典的 LookAt 矩阵构建方法。
    
    数学原理：构建一个正交基 (Right, Up, Front)。
    通常相机坐标系定义为：-Z 轴为视线方向 (Forward)，Y 轴为上方 (Up)，X 轴为右方 (Right)。
    
    参数:
        direction (torch.Tensor): 目标视线向量（从相机位置指向目标点）。
        up (torch.Tensor): 世界坐标系中的“上方”向量，默认为 Z 轴 [0, 0, 1]。

    Calculate rotation matrix to look at a specific direction.
    """
    # 1. 计算前向向量 (Front/Forward)，并归一化
    # 注意：这里假设输出矩阵的列向量分别代表坐标轴。
    # 很多系统中相机看向 -Z，所以这里最后的 rotation_matrix 第三列取了 -front
    front = torch.nn.functional.normalize(direction, dim=-1)

    # 2. 计算右向向量 (Right)
    # 利用叉积 (Cross Product): Right = Front × World_Up
    # 这一步保证 Right 向量同时垂直于 Front 和 World_Up
    right = torch.nn.functional.normalize(torch.cross(front, up), dim=-1)

    # 3. 重新计算上向向量 (Up)
    # 利用叉积: Up = Right × Front
    # 这一步保证坐标系正交（Orthogonal），修正原始 Up 向量并未严格垂直于 Front 的情况
    up = torch.cross(right, front)

    # 4. 堆叠构建旋转矩阵 R = [Right, Up, -Front]
    # 这是一个 3x3 矩阵，列向量分别为相机坐标系的 X, Y, Z 轴在世界坐标系下的方向
    rotation_matrix = torch.stack([right, up, -front], dim=-1)
    return rotation_matrix

def get_interp_novel_trajectories(
    dataset_type: str,
    scene_idx: str,
    original_cam2global_poses: Dict[int, torch.Tensor], # 原名 per_cam_poses
    original_ego2global_poses: torch.Tensor,            # [核心] 显式传入 Ego 位姿
    traj_type: str = "front_center_interp",
    target_frames: int = 100,
    nusc_meta: dict = None,
    gt_boxes_seq: list = None
) -> Dict[int, torch.Tensor]:
    """
    NTGM 核心实现 (重构完整版 - 显式坐标系)
    
    参数:
    - original_cam2global_poses: 原始相机位姿字典 {cam_id: (T, 4, 4)}
    - original_ego2global_poses: 原始车身位姿 (T, 4, 4) -> 所有轨迹变形的基准
    """
    
    # 获取轨迹长度
    original_frames = original_ego2global_poses.shape[0]
    device = original_ego2global_poses.device

    # ================= Case A: Fallback (无 Meta 信息 / 非 NTGM 模式) =================
    # 如果没有地图或物体信息，或者 traj_type 是旧版纯插值类型，使用旧逻辑
    # 注意：旧的 generator 函数 (如 front_center_interp) 仍然期望 Camera Poses
    # 为了兼容，我们这里传入 Cam0 Pose，生成完 Cam0 轨迹后，再反推其他相机
    if nusc_meta is None or gt_boxes_seq is None:
        print("[Warning] No metadata provided. Using legacy blind interpolation.")
        
        # 定义旧版生成器映射
        trajectory_generators = {
            "front_center_interp": front_center_interp,
            "s_curve": s_curve,
            "three_key_poses": three_key_poses_trajectory,
            "interp": center_interp,
            "bias": center_bias,
            # 注意：旧版 change_lane 和 acc/dec 在这里不再推荐使用，但为了防止报错保留映射
            "change_lane_left": change_lane_left, 
            "change_lane_right": change_lane_right,
            "acc": acc_traj,
            "dec": dec_traj
        }
        
        if traj_type not in trajectory_generators:
             # 如果是未知的类型，尝试直接返回原轨迹
             print(f"[Warning] Unknown traj_type {traj_type}, returning original.")
             return original_cam2global_poses

        # 调用旧生成器 (注意：旧生成器可能期望的是 Cam Pose，所以传 original_cam2global_poses)
        # 这里为了简单，我们只让旧生成器处理 Cam 0，然后传播
        raw_traj_cam0 = trajectory_generators[traj_type](
            dataset_type, original_cam2global_poses, original_frames, target_frames
        )
        
        # 使用旧版刚体传播 (Cam0 -> All)
        # 因为旧生成器输出的是 Cam0 轨迹，不是 Ego
        return propagate_poses_to_all_cameras(raw_traj_cam0, original_cam2global_poses)


    # ================= Case B: NTGM 模式 (基于 Ego 的安全轨迹生成) =================
    print(f"[NTGM] Generating safe trajectory for {traj_type} based on Ego Poses...")
    assessor = NuScenesSafetyAssessor(nusc_meta['dataroot'], nusc_meta['location'])
    
    # 初始化变量
    novel_ego2global_list = []
    
    # --- 分支 1: 横向变道 (Robust Lane Change) ---
    if 'left' in traj_type or 'right' in traj_type:
        print("[NTGM] Logic: Robust Lateral Shift (Current-Frame Reference).")
        
        total_frames = original_frames
        target_max = 3.0  # 目标偏移量 3米
        
        # NuScenes Ego坐标系: Y轴正向为左 (Left)，Y轴负向为右 (Right)
        y_sign_ego = 1.0 if 'left' in traj_type else -1.0

        # 生成 Sigmoid 平滑偏移曲线
        t_steps = np.linspace(-6, 6, total_frames)
        sigmoid = 1 / (1 + np.exp(-t_steps))
        offsets = (sigmoid - sigmoid.min()) / (sigmoid.max() - sigmoid.min()) * target_max

        for t in range(total_frames):
            # A. 获取当前帧 Ego 位姿
            curr_ego2global = original_ego2global_poses[t] 
            
            # B. 构造局部偏移矩阵 (沿 Y 轴)
            offset_val = offsets[t]
            shift_in_ego = torch.eye(4, device=device)
            shift_in_ego[1, 3] = y_sign_ego * offset_val 
            
            # C. 右乘矩阵应用偏移
            novel_ego2global = torch.matmul(curr_ego2global, shift_in_ego)
            novel_ego2global_list.append(novel_ego2global)

    # --- 分支 2: 纵向变速 (Longitudinal Acc/Dec) ---
    elif 'acc' in traj_type or 'dec' in traj_type:
        print("[NTGM] Logic: Longitudinal Shift (Safety-Aware Greedy Search).")
        
        # 确定参数 (X轴为纵向，前正后负)
        move_axis = 0 
        move_sign = 1.0 if 'acc' in traj_type else -1.0
        target_max = 20 # 最大加速/减速距离 (累计)
        
        # 准备基准参考系 (第0帧 Ego)
        # 注意：纵向运动可以用 T0 参考系，因为主要关注前后距离，受转弯影响较小(相对横向而言)
        # 但为了严谨，最好也用当前帧。不过为了保持贪心搜索逻辑(碰撞检测)，这里保留贪心逻辑。
        
        pose_t0 = original_ego2global_poses[0]
        pose_t0_inv = torch.inverse(pose_t0)
        
        current_offset = 0.0
        step_size = target_max / float(target_frames) * 1.5 
        
        for t in range(target_frames):
            idx = min(t, len(original_ego2global_poses)-1)
            base_world = original_ego2global_poses[idx]
            
            # 转到 Ego Start 局部系
            base_local = torch.matmul(pose_t0_inv, base_world)
            
            # 贪心搜索步长
            box_idx = min(t, len(gt_boxes_seq)-1)
            attempt_step = step_size
            best_valid_offset = current_offset
            
            if current_offset < target_max:
                for _ in range(3): 
                    proposed_offset = current_offset + attempt_step
                    if proposed_offset > target_max: proposed_offset = target_max
                    
                    # 施加偏移 (X 轴)
                    temp_local = base_local.clone()
                    temp_local[move_axis, 3] += move_sign * proposed_offset
                    
                    # 转回世界坐标检查
                    temp_world = torch.matmul(pose_t0, temp_local)
                    
                    # 安全检查 (使用 Ego Polygon)
                    poly = assessor.get_ego_polygon(temp_world.cpu().numpy())
                    is_safe = assessor.is_in_drivable_area(poly) and \
                              assessor.check_dynamic_collision(poly, gt_boxes_seq[box_idx])
                    
                    if is_safe:
                        best_valid_offset = proposed_offset
                        break 
                    else:
                        attempt_step /= 2.0 
            
            current_offset = best_valid_offset
            
            # 生成最终位姿
            final_local = base_local.clone()
            final_local[move_axis, 3] += move_sign * current_offset
            final_world = torch.matmul(pose_t0, final_local)
            
            novel_ego2global_list.append(final_world)

    else:
        # 未知类型，回退到原始轨迹
        print(f"[Warning] Unknown NTGM traj_type {traj_type}, returning original.")
        novel_ego2global_list = [p for p in original_ego2global_poses]

    # --- 统一输出处理 ---
    # 1. 堆叠生成的新 Ego 轨迹
    novel_ego2global_tensor = torch.stack(novel_ego2global_list)
    
    # 2. 刚体传播: Ego -> All Cameras
    # 无论 Ego 怎么动，相机都通过固定的外参跟随
    novel_cam2global_dict = propagate_ego_to_cameras(
        novel_ego2global_poses=novel_ego2global_tensor,
        original_ego2global_poses=original_ego2global_poses,
        original_cam2global_dict=original_cam2global_poses
    )
    
    # 3. 将新 Ego 轨迹也放入字典 (Key -1) 方便上层调用
    novel_cam2global_dict[-1] = novel_ego2global_tensor
    
    return novel_cam2global_dict

def propagate_ego_to_cameras(
    novel_ego2global_poses: torch.Tensor, 
    original_ego2global_poses: torch.Tensor,
    original_cam2global_dict: Dict[int, torch.Tensor]
) -> Dict[int, torch.Tensor]:
    """
    [刚体传播 - 显式坐标系]
    基于 Ego 的新轨迹，利用刚体约束，计算所有相机的对应新轨迹。
    
    数学原理:
    1. 计算外参: T_ego2cam = (T_original_ego2global)^-1 @ T_original_cam2global
    2. 应用外参: T_novel_cam2global = T_novel_ego2global @ T_ego2cam
    
    参数:
    - novel_ego2global_poses: (T, 4, 4) 新生成的 Ego 轨迹
    - original_ego2global_poses: (T, 4, 4) 原始 Ego 轨迹 (用于计算外参)
    - original_cam2global_dict: {cam_id: (T, 4, 4)} 原始相机轨迹
    """
    device = novel_ego2global_poses.device
    novel_cam_dict = {}
    
    # 假设传感器之间的相对位置（外参）是固定的，因此只需要取第 0 帧来计算
    # T_ego2global_0: 第0帧 Ego 到 Global 的变换矩阵
    T_ego2global_0 = original_ego2global_poses[0].to(device)
    
    # T_global2ego_0: 第0帧 Global 到 Ego 的变换矩阵 (即逆矩阵)
    T_global2ego_0 = torch.inverse(T_ego2global_0)
    
    for cam_id, cam_poses in original_cam2global_dict.items():
        # T_cam2global_0: 第0帧 Cam 到 Global 的变换矩阵
        T_cam2global_0 = cam_poses[0].to(device)
        
        # 1. 计算相对外参: Ego -> Cam (T_ego2cam)
        # 公式推导: 
        #   Pos_Global = Ego_Mat @ Pos_Ego
        #   Pos_Global = Cam_Mat @ Pos_Cam
        #   => Ego_Mat @ Pos_Ego = Cam_Mat @ Pos_Cam
        #   => Pos_Ego = (Ego_Mat^-1 @ Cam_Mat) @ Pos_Cam
        #   所以 T_ego2cam = Ego_Mat^-1 @ Cam_Mat
        T_ego2cam = torch.matmul(T_global2ego_0, T_cam2global_0)
        
        # 2. 应用到新轨迹
        # New_Cam_Global = New_Ego_Global @ T_ego2cam
        # 维度说明: 
        #   novel_ego2global_poses 是 (T, 4, 4)
        #   T_ego2cam 是 (4, 4)
        #   PyTorch 会自动进行广播乘法: (T, 4, 4) x (4, 4) -> (T, 4, 4)
        novel_cam_poses = torch.matmul(novel_ego2global_poses, T_ego2cam)
        
        novel_cam_dict[cam_id] = novel_cam_poses
        
    return novel_cam_dict

# --- 辅助函数：刚体传播 ---
def propagate_poses_to_all_cameras(
    novel_poses_cam0: torch.Tensor, 
    original_poses_all: Dict[int, torch.Tensor]
) -> Dict[int, torch.Tensor]:
    """
    [刚体传播] 将主相机(Cam 0)的新轨迹，根据刚体约束，传播给所有其他相机。
    """
    # 确保在同一设备上计算
    device = novel_poses_cam0.device
    
    # 结果字典，先存入主相机的新轨迹
    novel_poses_all = {0: novel_poses_cam0}
    
    # 1. 获取原始数据第0帧的主相机位姿 (T_world->cam0)
    original_pose_cam0_t0 = original_poses_all[0][0].to(device)
    
    # 2. 计算主相机位姿的逆矩阵 (T_cam0->world)
    inv_original_pose_cam0 = torch.inverse(original_pose_cam0_t0)
    
    # 遍历所有相机
    for cam_id, poses in original_poses_all.items():
        if cam_id == 0:
            continue
            
        # 3. 计算相对外参: T_cam0->cami
        original_pose_cami_t0 = poses[0].to(device)
        rel_pose_cam0_to_cami = torch.matmul(inv_original_pose_cam0, original_pose_cami_t0)
        
        # 4. 应用到新轨迹: 计算相机 i 的新世界坐标
        novel_poses_cami = torch.matmul(novel_poses_cam0, rel_pose_cam0_to_cami)
        novel_poses_all[cam_id] = novel_poses_cami
        
    return novel_poses_all

# --- 以下是具体的轨迹生成策略函数 ---

def lane_shift_left_3(
    dataset_type: str, per_cam_poses: Dict[int, torch.Tensor], original_frames: int, target_frames: int, num_loops: int = 1
) -> torch.Tensor:
    """
    模拟车辆瞬间“平移”到了左侧 3 米处的车道上。这是一个硬约束的平移，
    通常用于生成车辆已经在左侧车道行驶的数据。
    Interpolate key frames from the front center camera.
    """

    cam_poses = per_cam_poses[0]
    # 如果目标帧数大于当前帧数，先进行插值扩充
    if target_frames>len(cam_poses):
        cam_poses = center_interp(
            None,
            per_cam_poses,
            None,
            target_frames)
        # cam_poses = per_cam_poses[0]
    for i,cam_pose in enumerate(cam_poses):
        # cam_pose[1, 3] 对应位姿矩阵第 1 行第 3 列（即 Y 坐标）
        cam_pose[1,3]+=3
    return cam_poses

def front_center_interp(
    dataset_type: str, per_cam_poses: Dict[int, torch.Tensor], original_frames: int, target_frames: int, num_loops: int = 1
) -> torch.Tensor:
    """
    策略：对前视中间相机 (ID 0) 进行下采样，选取部分关键帧进行插值。
    这通常用于生成比原始轨迹更平滑、帧率更高或更低的轨迹。
    Interpolate key frames from the front center camera.
    """
    assert 0 in per_cam_poses.keys(), "Front center camera (ID 0) is required for front_center_interp"
    # TODO：对于不同的数据集如何确定间隔
    # [::original_frames//4] 表示每隔 original_frames//4 帧取一帧作为关键帧
    # 目的是减少抖动，通过稀疏的关键帧拟合出一条平滑曲线
    key_poses = per_cam_poses[0][::original_frames//4]  # Select every 4th frame as key frame
    return interpolate_poses(key_poses, target_frames)

def center_interp(
    dataset_type: str, per_cam_poses: Dict[int, torch.Tensor], original_frames: int, target_frames: int, num_loops: int = 1
) -> torch.Tensor:
    """Interpolate key frames from the front center camera."""
    assert 0 in per_cam_poses.keys(), "Front center camera (ID 0) is required for front_center_interp"
    key_poses = per_cam_poses[0]  # Select every 4th frame as key frame
    return interpolate_poses(key_poses, target_frames)

def center_bias(
    dataset_type: str, per_cam_poses: Dict[int, torch.Tensor], original_frames: int, target_frames: int, num_loops: int = 1
) -> torch.Tensor:
    """
    Interpolate key frames from the front center camera.
    在前进方向上施加一个恒定的偏移量。模拟车辆比实际记录的位置靠前 1 米。
    """
    cam_poses = per_cam_poses[0]
    if target_frames>len(cam_poses):
        cam_poses = center_interp(
            None,
            per_cam_poses,
            None,
            target_frames)
    for i,cam_pose in enumerate(cam_poses):
        cam_pose[0,3]+=1
    return cam_poses

def acc_traj(
    dataset_type: str, per_cam_poses: Dict[int, torch.Tensor], original_frames: int, target_frames: int, num_loops: int = 1
) -> torch.Tensor:
    """
    模拟车辆加速前进。与 center_bias 不同，这里的偏移量不是恒定的，而是随时间线性增加的。
    Interpolate key frames from the front center camera.
    """
    
    cam_poses = per_cam_poses[0]
    if target_frames>len(cam_poses):
        cam_poses = center_interp(
            None,
            per_cam_poses,
            None,
            target_frames)
    for i,cam_pose in enumerate(cam_poses):
        cam_pose[0,3]+=0.1*i
    return cam_poses

def dec_traj(
    dataset_type: str, per_cam_poses: Dict[int, torch.Tensor], original_frames: int, target_frames: int, num_loops: int = 1
) -> torch.Tensor:
    """Interpolate key frames from the front center camera."""

    cam_poses = per_cam_poses[0]
    for i,cam_pose in enumerate(cam_poses):
        cam_pose[0,3]-=0.1*i
    return cam_poses

def change_lane_left(
    dataset_type: str, per_cam_poses: Dict[int, torch.Tensor], original_frames: int, target_frames: int, num_loops: int = 1
) -> torch.Tensor:
    """Interpolate key frames from the front center camera."""

    cam_poses = per_cam_poses[0]
    if target_frames>len(cam_poses):
        cam_poses = center_interp(
            None,
            per_cam_poses,
            None,
            target_frames)
        # cam_poses = per_cam_poses[0]
    for i,cam_pose in enumerate(cam_poses):
        cam_pose[1,3]+=0.1*i
    return cam_poses

def change_lane_right(
    dataset_type: str, per_cam_poses: Dict[int, torch.Tensor], original_frames: int, target_frames: int, num_loops: int = 1
) -> torch.Tensor:
    """Interpolate key frames from the front center camera."""

    cam_poses = per_cam_poses[0]
    if target_frames>len(cam_poses):
        cam_poses = center_interp(
            None,
            per_cam_poses,
            None,
            target_frames)
        # cam_poses = per_cam_poses[0]
    for i,cam_pose in enumerate(cam_poses):
        cam_pose[1,3]-=0.1*i
    return cam_poses

def s_curve(
    dataset_type: str, per_cam_poses: Dict[int, torch.Tensor], original_frames: int, target_frames: int
) -> torch.Tensor:
    """
    策略：构建 S 形曲线轨迹。
    利用车上安装的不同位置的相机（左、中、右）作为关键点来合成轨迹。
    Create an S-shaped trajectory using the front three cameras.
    """
    assert all(cam in per_cam_poses.keys() for cam in [0, 1, 2]), "Front three cameras (IDs 0, 1, 2) are required for s_curve"
    # 构造关键帧序列：
    # 1. 0号相机起始帧
    # 2. 1号相机 (假设是左侧) 的 1/4 处帧
    # 3. 0号相机 (中间) 的 1/2 处帧
    # 4. 2号相机 (假设是右侧) 的 3/4 处帧
    # 5. 0号相机 结束帧
    key_poses = torch.cat([
        per_cam_poses[0][0:1],
        per_cam_poses[1][original_frames//4:original_frames//4+1],
        per_cam_poses[0][original_frames//2:original_frames//2+1],
        per_cam_poses[2][3*original_frames//4:3*original_frames//4+1],
        per_cam_poses[0][-1:]
    ], dim=0)
    return interpolate_poses(key_poses, target_frames)

def three_key_poses_trajectory(
    dataset_type: str,
    per_cam_poses: Dict[int, torch.Tensor],
    original_frames: int,
    target_frames: int
) -> torch.Tensor:
    """
    Create a trajectory using three key poses:
    1. First frame of front center camera
    2. Middle frame with interpolated rotation and position from camera 1 or 2
    3. Last frame of front center camera

    The rotation of the middle pose is calculated using Slerp between
    the start frame and the middle frame of camera 1 or 2.

    Args:
        dataset_type (str): Type of the dataset (e.g., "waymo", "pandaset", etc.).
        per_cam_poses (Dict[int, torch.Tensor]): Dictionary of camera poses.
        original_frames (int): Number of original frames.
        target_frames (int): Number of frames in the output trajectory.

    Returns:
        torch.Tensor: Trajectory of shape (target_frames, 4, 4).
    """
    assert 0 in per_cam_poses.keys(), "Front center camera (ID 0) is required"
    assert 1 in per_cam_poses.keys() or 2 in per_cam_poses.keys(), "Either camera 1 or camera 2 is required"

    # First key pose: First frame of front center camera
    start_pose = per_cam_poses[0][0]
    key_poses = [start_pose]

    # Select camera for middle frame
    middle_frame = int(original_frames // 2)
    chosen_cam = np.random.choice([1, 2])

    middle_pose = per_cam_poses[chosen_cam][middle_frame]

    # Calculate interpolated rotation for middle pose
    start_rotation = R.from_matrix(start_pose[:3, :3].cpu().numpy())
    middle_rotation = R.from_matrix(middle_pose[:3, :3].cpu().numpy())
    slerp = Slerp([0, 1], R.from_quat([start_rotation.as_quat(), middle_rotation.as_quat()]))
    interpolated_rotation = slerp(0.5).as_matrix()

    # Create middle key pose with interpolated rotation and original translation
    middle_key_pose = torch.eye(4, device=start_pose.device)
    middle_key_pose[:3, :3] = torch.tensor(interpolated_rotation, device=start_pose.device)
    middle_key_pose[:3, 3] = middle_pose[:3, 3]  # Keep the original translation
    key_poses.append(middle_key_pose)

    # Third key pose: Last frame of front center camera
    key_poses.append(per_cam_poses[0][-1])

    # Stack the key poses and interpolate
    key_poses = torch.stack(key_poses)
    return interpolate_poses(key_poses, target_frames)
