"""
该脚本定义了一个名为 Occ2LiDARDatasetNKSRGen 的数据集类，
其核心功能是加载成对的“3D体素占据网格 (Occupancy)”与“激光雷达点云 (LiDAR)”数据，
并进行预处理、增强和特征编码，以便输入神经网络进行训练。
该脚本的主要任务是将磁盘上的 NuScenes 数据集文件读取到内存中，并将其转换为深度学习模型所需的张量格式。
"""

from collections import defaultdict
import numpy as np
import numba as nb
import copy
import os
from glob import glob
import json
import pickle
from pyquaternion import Quaternion
import torch
from chamferdist import ChamferDistance
from ..dataset import DatasetTemplate
from ..augmentor.data_augmentor_occ2lidar import DataAugmentorOcc2LiDAR
from .occ_lidar import Occ2LiDARDataset
from .nuscenes_constants import (NUSCENES_ELEVATION_MAPPING, NUSCENES_SKIP_ELEVATION_CHANNELS, NUSCENES_AZIMUTH_RESOLUTION, 
                                 DUMMY_DISTANCE_VALUE, MAX_RELECTANCE_VALUE, LIDAR_CHANNELS, LIDAR_FREQUENCY)
from .utils import poses as pose_utils

def voxel2world(voxel,
                voxel_size=np.array([0.125, 0.125, 0.125]),
                pc_range=np.array([-50.0, -50.0, -5.0, 50.0, 50.0, 3.0])):
    """
    将体素索引坐标转换为世界物理坐标。
    Input:
        voxel: [N, 3] 体素索引 (u, v, w)
    Output:
        [N, 3] 物理坐标 (x, y, z)
    voxel: [N, 3]
    """
    return voxel * voxel_size[None, :] + pc_range[:3][None, :]


def world2voxel(wolrd,
                voxel_size=np.array([0.2, 0.2, 0.2]),
                pc_range=np.array([-50.0, -50.0, -5.0, 50.0, 50.0, 3.0])):
    """
    将世界物理坐标量化为体素索引坐标。
    Input:
        wolrd: [N, 3] 物理坐标 (x, y, z)
    Output:
        [N, 3] 体素索引 (u, v, w)
    wolrd: [N, 3]
    """
    return (wolrd - pc_range[:3][None, :]) / voxel_size[None, :]

# 使用 Numba 进行 JIT 加速，处理体素标签冲突问题
# u1: uint8, u8: uint16, i8: int64
@nb.jit('u1[:,:,:](u1[:,:,:],i8[:,:])', nopython=True, cache=True, parallel=False)
def nb_process_label(processed_label, sorted_label_voxel_pair):
    """
    处理多点落入同一体素时的标签竞争问题。
    通常采用多数投票(Majority Voting)或最后写入优先策略。
    
    参数:
        processed_label: [X, Y, Z] 初始化的体素网格
        sorted_label_voxel_pair: [N, 4] 排序后的点列表，包含 [x, y, z, label]
    """
    label_size = 256
    counter = np.zeros((label_size,), dtype=np.uint16)
    # 初始化第一个点的计数
    counter[sorted_label_voxel_pair[0, 3]] = 1
    cur_sear_ind = sorted_label_voxel_pair[0, :3]
    for i in range(1, sorted_label_voxel_pair.shape[0]):
        cur_ind = sorted_label_voxel_pair[i, :3]
        # 如果当前点坐标与上一个点坐标不同，说明进入了新的体素
        if not np.all(np.equal(cur_ind, cur_sear_ind)):
            # 结算上一个体素的标签：取出现次数最多的类别 (argmax)
            processed_label[cur_sear_ind[0], cur_sear_ind[1], cur_sear_ind[2]] = np.argmax(counter)
            # 重置计数器和当前索引
            counter = np.zeros((label_size,), dtype=np.uint16)
            cur_sear_ind = cur_ind
            # 累加当前类别的计数
        counter[sorted_label_voxel_pair[i, 3]] += 1
    # 处理最后一个体素
    processed_label[cur_sear_ind[0], cur_sear_ind[1], cur_sear_ind[2]] = np.argmax(counter)

    return processed_label

def load_occ_gt(occ_path,  ## ori 800*800*64, grid_size downsample
                grid_size=np.array([500, 500, 40 ]), # 200, 200, 16
                unoccupied=0,
                resample=False):
    """
    加载并处理 Occupancy 真值数据。
    支持重采样和噪声过滤。
    """
    #  [z y x cls] or [z y x vx vy vz cls]
    pcd = np.load( occ_path, encoding='bytes', allow_pickle=True)
    if not resample:
        return pcd
    # 提取标签通道
    pcd_label = pcd[..., -1:]
    # 将标签为0的点视为噪声(255)，避免混淆
    pcd_label[pcd_label == 0] = 255

    # 坐标转换：体素中心对齐 -> 世界坐标
    pcd_np_cor = voxel2world(pcd[..., [0, 1, 2]] + 0.5)  # x y z
    untransformed_occ = copy.deepcopy(pcd_np_cor)  # N 4

    # bevdet augmentation
    # pcd_np_cor = (results['bda_mat'] @ torch.from_numpy(pcd_np_cor).unsqueeze(-1).float()).squeeze(-1).numpy()
    # 转换回体素坐标 (此处可能涉及分辨率变化，故称为重采样)
    pcd_np_cor = world2voxel(pcd_np_cor)

    # 边界截断，确保坐标在网格范围内 make sure the point is in the grid
    pcd_np_cor = np.clip(pcd_np_cor, np.array([0, 0, 0]), grid_size - 1)
    transformed_occ = copy.deepcopy(pcd_np_cor)
    pcd_np = np.concatenate([pcd_np_cor, pcd_label], axis=-1)

    # 按坐标排序，这是 nb_process_label 正常工作的前提 255: noise, 1-16 normal classes, 0 unoccupied
    pcd_np = pcd_np[np.lexsort((pcd_np_cor[:, 0], pcd_np_cor[:, 1], pcd_np_cor[:, 2])), :]
    pcd_np = pcd_np.astype(np.int64)
    # 初始化体素网格
    processed_label = np.ones(grid_size, dtype=np.uint8) * unoccupied
    # 调用 Numba 加速函数处理标签
    processed_label = nb_process_label(processed_label, pcd_np)
    # 过滤噪声
    noise_mask = processed_label == 255
    processed_label[noise_mask] = 0
    return processed_label

def cartesian_to_spherical(coords):
    """
    特征工程：笛卡尔坐标系 -> 球面坐标系转换。
    为模型提供显式的距离(r)和角度(theta, phi)特征。
    """
    x = coords[:, 0]
    y = coords[:, 1]
    z = coords[:, 2]
    
    
    r = np.sqrt(x**2 + y**2 + z**2)
    
    # 方位角 Azimuth
    theta = np.arctan2(y, x)
    
    # 极角 Polar angle (elevation related)
    phi = np.arctan2(np.sqrt(x**2 + y**2), z)
 
    return np.stack((theta, phi, r), axis=-1)

class Occ2LiDARDatasetNKSRGen(Occ2LiDARDataset):
    """
    NKSR 生成任务专用的 Occupancy-LiDAR 数据集加载类。
    继承自 Occ2LiDARDataset。
    """
    def __init__(self, dataset_cfg, class_names, training=True, root_path=None, logger=None):
        DatasetTemplate.__init__(self,
            dataset_cfg=dataset_cfg, class_names=class_names, training=training, root_path=root_path, logger=logger
        )
        # 初始化路径配置
        self.lidar_root = dataset_cfg.lidar_root
        occ_root = dataset_cfg.occ_root
        occ_anno_file = dataset_cfg.occ_anno_file
        split_root = dataset_cfg.split_root
        # 初始化网格参数
        self.n_points_in_voxel = dataset_cfg.N_POINTS_IN_VOXEL
        self.class_names = class_names
        self.point_cloud_range = dataset_cfg.POINT_CLOUD_RANGE
        self.occ_size = dataset_cfg.GRID_SIZE
        self.occ_voxel_size = dataset_cfg.VOXEL_SIZE
        self.occ_root = occ_root
 
        # self.full_list = full_list

        # train list or val list
        # 根据运行模式(Train/Val/Test)加载对应的数据划分文件
        if self.mode == 'train':
            # 优先从配置读取，如果没有则使用默认值
            split_file = dataset_cfg.DATA_SPLIT.get('train', 'nuScenes_nksr_occ_train.json')
            info_file = dataset_cfg.train_info
        elif self.mode == 'val' or self.mode == 'test':
            # 优先从配置读取，这样你的命令行参数就能生效了
            split_file = dataset_cfg.DATA_SPLIT.get('test', 'nuScenes_nksr_occ_val.json')
            info_file = dataset_cfg.val_info
        else:
            raise NotImplementedError
        
        # 加载样本列表 (Token List)
        with open(os.path.join(split_root, split_file), 'r') as split_json:
            self.full_list = json.load(split_json)
        # 加载 Occupancy 到 LiDAR 的文件名映射
        self.length = len(self.full_list)
        with open(occ_anno_file, "r") as anno_json:
            self.sample_dict = json.load(anno_json)

        # 预计算一些尺度因子（如果需要）
        self.scale_xyz = self.occ_size[0] * self.occ_size[1] * self.occ_size[2]
        self.scale_yz = self.occ_size[1] * self.occ_size[2]
        self.scale_z = self.occ_size[2]

        # 初始化数据增强器
        del self.data_augmentor
        self.data_augmentor = DataAugmentorOcc2LiDAR(
            self.root_path, self.dataset_cfg.DATA_AUGMENTOR, self.class_names, logger=self.logger
        ) if self.training else None

        # 是否计算缺失点 (Ray Casting相关)
        self.compute_missing_points = self.dataset_cfg.get('COMPUTE_MISSING_POINTS', False) and self.training
        if self.compute_missing_points:
            self.load_infos(info_file)

    def __getitem__(self, idx):
        """
        核心数据加载函数。
        """
        input_dict = {}
        # 1. 获取文件名并构建路径
        occ_filename = self.full_list[str(idx)]
        input_dict['frame_id'] = '-'.join(occ_filename.split('/'))
        # 构建 .npz 文件路径
        occ_filepath = self.occ_root + "/" + occ_filename.split('/')[0]+ ".npz"
        # 异常处理：文件不存在则随机读取另一个样本
        if not os.path.exists(occ_filepath):
            return self.__getitem__(np.random.randint(0, len(self)))
        # 2. 读取 Occupancy 数据 (稠密转稀疏)
        # 加载稠密体素网格
        occ_dense = np.load(occ_filepath)['occ'] # 使用 occ_dense 避免变量名混淆
        
        # ==================== [核心修复] ====================
        # 过滤掉 Label 17 (Empty/Free) 和 Label 0 (Noise)
        # 这一步至关重要，因为你的数据中 17 代表空闲空间，如果传入网络会导致全是噪点
        valid_mask = (occ_dense != 17) & (occ_dense != 0)
        
        # 使用 mask 提取非空体素的坐标
        # np.nonzero 返回 tuple (z_idxs, y_idxs, x_idxs)
        z_idxs, y_idxs, x_idxs = np.nonzero(valid_mask)
        
        # 堆叠坐标并调整顺序 (X, Y, Z) -> [x, y, z]
        occ_loc = np.stack([x_idxs, y_idxs, z_idxs], axis=-1)
        
        # 提取对应的 Label 值
        occ_vals = occ_dense[z_idxs, y_idxs, x_idxs][:, None]
        
        # 构建稀疏列表: [x, y, z, label]
        occ = np.concatenate([occ_loc, occ_vals], axis=-1)
        # ====================================================

        # 3. 读取对应的 LiDAR 点云数据
        lidar_filename = os.path.join(self.lidar_root ,self.sample_dict[occ_filename])
        # 如果需要 Ray Casting 计算 Viewpoint 相关信息，需要加载 Pose
        if self.compute_missing_points:
            cur_token = occ_filename.split('/')[0]
            seq_id = self.token_to_seq_id_map[occ_filename.split('/')[0]]
            seq_infos = self.seq_id_to_info_map[seq_id]
            tokens = [info['token'] for info in seq_infos]
            times = self.seq_id_to_times[seq_id]
            poses = self.seq_id_to_poses[seq_id]
            cur_time = times[tokens.index(cur_token)]
            cur_pose = poses[tokens.index(cur_token)]
            lidar, did_return = self.load_nuscenes_laserscan(lidar_filename, lidar_range = self.point_cloud_range, poses=poses, times=times, cur_time=cur_time, cur_pose=cur_pose)
        else:
            lidar, did_return = self.load_nuscenes_laserscan(lidar_filename, lidar_range = self.point_cloud_range)
        
        # occ_path = self.sample_dict.get(  os.path.join(*lidar_filename.split("/")[-3:]), "None"  )
        # #print( occ_path )
        # occ_path_out = self.occ_root + "scene_"+ occ_path.split("/")[0] +"/occupancy/" + occ_path.split("/")[1] + ".npy"
        # #print( occ_path_out )
        # occ = np.load(occ_path_out, encoding='bytes', allow_pickle=True)
        
        input_dict['points'] = lidar
        input_dict['did_return'] = did_return
        # to xyz(absolute coords) for data augmentor
        input_dict['occ'] = occ[:, [2, 1, 0, 3]].astype(lidar.dtype)
        voxel_size = np.array(self.voxel_size).reshape((-1, 3))
        pc_range = np.array(self.point_cloud_range[:3]).reshape((-1, 3))
        input_dict['occ'][:, :3] = (input_dict['occ'][:, :3] + 0.5) * voxel_size + pc_range

        vis = False
        if vis:
            rad = np.zeros((input_dict['points'].shape[0], 3))
            rad[:, 0] = 255
            white = 255 * np.ones((input_dict['occ'].shape[0], 3))
            for_vis = np.concatenate([np.concatenate([input_dict['points'][:, :3], rad], axis=-1), np.concatenate([input_dict['occ'][:, :3], white], axis=-1)], axis=0)
            for_vis.astype('float32').tofile('z.bin')


        data_dict = self.prepare_data(data_dict=input_dict)

        vis = False
        if vis:
            rad = np.zeros((data_dict['points'].shape[0], 3))
            rad[:, 0] = 255
            white = 255 * np.ones((data_dict['occ'].shape[0], 3))
            for_vis = np.concatenate([np.concatenate([data_dict['points'][:, :3], rad], axis=-1), np.concatenate([data_dict['occ'][:, :3], white], axis=-1)], axis=0)
            for_vis.astype('float32').tofile('z.bin')

        # occ feature (x, y, z, theta, phi, r, cls)
        # to zyx for voxelization
        data_dict['occ'][:, :3] = ((data_dict['occ'][:, :3] - pc_range) / voxel_size)
        data_dict['occ'] = data_dict['occ'].astype(occ.dtype)
        occ_range_mask = (data_dict['occ'][:, 0] >= 0) & (data_dict['occ'][:, 0] < self.grid_size[0]) & \
                        (data_dict['occ'][:, 1] >= 0) & (data_dict['occ'][:, 1] < self.grid_size[1]) & \
                        (data_dict['occ'][:, 2] >= 0) & (data_dict['occ'][:, 2] < self.grid_size[2])
        data_dict['occ'] = data_dict['occ'][occ_range_mask]
        data_dict['occ'] = data_dict['occ'][:, [2, 1, 0, 3]]
        
        xyz = data_dict['occ'][:, [2, 1, 0]]
        occ_labels = data_dict['occ'][:, -1]
        xyz = (xyz + 0.5) * voxel_size + pc_range
        tpr = cartesian_to_spherical(xyz)

        cls_encoded = np.eye(len(self.class_names))[occ_labels]
        occ_feature = np.concatenate([xyz, tpr, cls_encoded], axis=-1)
        data_dict['occ'] = np.concatenate([data_dict['occ'], occ_feature], axis=-1)

        vis = False
        if vis:
            rad = np.zeros((data_dict['points'].shape[0], 3))
            rad[:, 0] = 255
            white = 255 * np.ones((data_dict['occ'].shape[0], 3))
            for_vis = np.concatenate([np.concatenate([data_dict['points'][:, :3], rad], axis=-1), np.concatenate([data_dict['occ'][:, 4:7], white], axis=-1)], axis=0)
            for_vis.astype('float32').tofile('z.bin')

        vis = False
        if vis:
            C = data_dict['points_in_occ']
            choices = np.random.randint(0, C.shape[0], (1000,))
            choiced_pts = C[choices]
            choiced_pts = choiced_pts[(choiced_pts!=0).any(-1)][:, :3]
            choiced_occ = data_dict['occ'][choices][:, 4:7]
            rad = np.zeros((choiced_pts.shape[0], 3))
            rad[:, 0] = 255
            white = 255 * np.ones((choiced_occ.shape[0], 3))
            for_vis = np.concatenate([np.concatenate([choiced_pts, rad], axis=-1), np.concatenate([choiced_occ, white], axis=-1)], axis=0)
            for_vis.astype('float32').tofile('z.bin')

        xyz = data_dict['occ'][:, [2, 1, 0]].astype(np.int32)
        data_dict['grid'] = np.zeros(self.occ_size, dtype=bool)
        data_dict['grid'][xyz[:, 0], xyz[:, 1], xyz[:, 2]] = True
        data_dict['grid'] = torch.from_numpy(data_dict['grid'])       

        return data_dict
