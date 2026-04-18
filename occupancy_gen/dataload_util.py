import os
import pickle

import numpy as np
import torch
from pyquaternion import Quaternion
from read_occ_nksr import read_occ_oss
from torch.utils.data import Dataset


def nBEV1(data_b, ch_use):  # 18,200,200 -> 1,200,200
    """
    将多通道的 BEV map 转换为单通道的归一化索引 map。
    Args:
        data_b: 原始 BEV 数据 (Channels, H, W)
        ch_use: 需要使用的通道索引列表
    """
    data_b = data_b[ch_use] # 筛选需要的通道
    mask = data_b > 0.01    # 生成二值掩码
    # 这一步通过累加掩码并取最大值索引，将 One-hot/Multi-hot 转为 Class Index
    cumulative_mask = np.cumsum(mask, axis=0)
    max_index_map = np.argmax(cumulative_mask, axis=0)
    # 归一化到 [0, 1] 之间
    max_index_map = max_index_map / (len(ch_use) - 1)
    # 处理没有任何类别激活的像素，设为 -1
    all_zero_mask = np.all(mask == 0, axis=0)
    max_index_map[all_zero_mask] = -1
    # 增加一个维度变为 (1, H, W)
    data_b = np.array([max_index_map])
    return data_b


def rot_flip(input):  # (C,H,W)
    """
    对输入张量进行旋转和翻转操作，用于数据增强或坐标系对齐。
    """
    # flip for the same xy oridinate like Zmid
    input = torch.rot90(input, k=1, dims=(1, 2)) # 逆时针旋转90度
    input = torch.flip(input, dims=[1])          # 沿 H 轴翻转
    return input


def cal_occ_meta(data_occ, meta_num):
    """
    计算 Occupancy 的统计元数据（各类别点的比例），作为模型的全局条件输入。
    """
    # 17 通常代表 empty/free space 或者 ignore label
    # all
    valid_pts_num = np.sum(data_occ != 17)
    # 计算有效点的总得分 (归一化)
    c_score = min(valid_pts_num / 50000, 1)
    # 计算特定类别的点数比例 (14: terrain, 15: manmade, 16: vegetation)
    terrain_pts = np.sum(data_occ == 14)
    c_terrain = min(terrain_pts / 7000, 1)

    manmade_pts = np.sum(data_occ == 15)
    c_manmade = min(manmade_pts / 16000, 1)

    vegetation_pts = np.sum(data_occ == 16)
    c_vegetation = min(vegetation_pts / 20000, 1)
    # 计算其他类别的点数
    pts_other = valid_pts_num - terrain_pts - manmade_pts - vegetation_pts
    c_other = min(pts_other / 25000, 1)

    if meta_num == 1:
        # 仅返回总体有效点比例
        # c_score= torch.tensor([c_score],dtype=torch.float)
        c_score = [c_score]
    elif meta_num == 4:
        # 返回详细的类别分布向量
        # c_score= torch.tensor([c_score,c_terrain,c_manmade,c_vegetation],dtype=torch.float)
        # c_score=[c_score,c_terrain,c_manmade,c_vegetation]
        c_score = [c_other, c_terrain, c_manmade, c_vegetation]

    return c_score


class CustomDataset_Tframe_continuous(Dataset):
    """
    标准连续帧数据集加载器。
    用于从场景中随机截取一段连续的时间序列进行训练。
    """
    def __init__(
        self,
        imageset,       # pkl info 文件路径
        gts_path,       # GT Occupancy 路径
        folder_b,       # BEV 数据路径
        bev_ch_use=None,# 使用的 BEV 通道
        meta_num=1,     # Meta 向量维度
        Tframe=6,       # 时间序列长度
        training=False, # 是否为训练模式
        return_token=False,
        return_ori_bev=False,
    ):
        with open(imageset, "rb") as f:
            data = pickle.load(f)
        self.nusc_infos = data["infos"]
        # 获取所有场景名和每个场景的长度
        self.scene_names = list(self.nusc_infos.keys())
        self.scene_lens = [len(self.nusc_infos[sn]) for sn in self.scene_names]

        self.gts_path = gts_path
        self.Bev_root = folder_b
        self.ch_use = bev_ch_use
        self.meta_num = meta_num
        self.Tframe = Tframe
        self.training = training
        self.return_token = return_token
        # with open("occ_token.pkl", 'rb') as f:
        #     self.token_dict=pickle.load(f)

    def __getitem__(self, index):
        # 确定场景
        scene_index = index % len(self.nusc_infos)
        scene_name = self.scene_names[scene_index]
        scene_len = self.scene_lens[scene_index]
        # 确定起始帧 idx1，保证 idx1 + Tframe 不越界
        max_return_len = self.Tframe  # scene_len
        idx1 = np.random.randint(0, scene_len - max_return_len)
        idx_s = list(range(idx1, idx1 + max_return_len))
        # 特殊情况：如果 Tframe=0，则返回整个场景
        if self.Tframe == 0:
            max_return_len = scene_len
            idx_s = list(range(0, max_return_len))

        occs = []
        tokens = []

        Bevs = []
        occ_metas = []
        Pose = []
        Bevs_ori = []

        # 遍历时间序列中的每一帧
        for idx in idx_s:
            token = self.nusc_infos[scene_name][idx]["token"]
            tokens.append(token)
            # 1. 加载 3D Occupancy GT
            label_file = os.path.join(self.gts_path, f"{scene_name}/{token}/labels.npz")
            label = np.load(label_file)
            occ = label["semantics"]
            occs.append(occ)
            # 2. 加载 BEV Map
            Bev_file = os.path.join(self.Bev_root, f"{token}.npz")
            Bev = np.load(Bev_file)
            Bev = Bev["arr_0"]
            Bevs_ori.append(Bev)  # 保存原始 BEV 18 200 200
            if self.ch_use:
                Bev = nBEV1(Bev, self.ch_use) # 压缩通道
            Bevs.append(Bev)
            # 3. 计算 Meta (语义统计)
            c_score = cal_occ_meta(occ, self.meta_num)
            occ_metas.append(c_score)
            # 4. 计算绝对位姿 (LiDAR -> Global)
            info = self.nusc_infos[scene_name][idx]
            ego2global_translation = info["ego2global_translation"]
            ego2global_rotation = info["ego2global_rotation"]
            ego2global = np.eye(4)
            ego2global[:3, :3] = Quaternion(ego2global_rotation).rotation_matrix
            ego2global[:3, 3] = np.array(ego2global_translation).T

            lidar2ego_r = Quaternion(info["lidar2ego_rotation"]).rotation_matrix
            lidar2ego = np.eye(4)
            lidar2ego[:3, :3] = lidar2ego_r
            lidar2ego[:3, 3] = np.array(info["lidar2ego_translation"]).T

            lidar2global = ego2global @ lidar2ego
            Pose.append(lidar2global)
        # 堆叠数据并转为 Tensor
        data_occ = np.stack(occs).astype(np.int64)
        data_occ = torch.from_numpy(data_occ)

        data_Bev = np.stack(Bevs).astype(np.float32)
        data_Bev = torch.from_numpy(data_Bev)
        # 对 BEV 进行旋转和翻转以匹配坐标系
        data_Bev = torch.rot90(data_Bev, k=1, dims=(2, 3))
        data_Bev = torch.flip(data_Bev, dims=[2])

        data_Bev_ori = np.stack(Bevs_ori)
        data_Bev_ori = torch.from_numpy(data_Bev_ori)
        # data_Bev_ori = torch.rot90(data_Bev_ori, k=1, dims=(2, 3))
        # data_Bev_ori = torch.flip(data_Bev_ori, dims=[2])

        data_metas = np.stack(occ_metas).astype(np.float32)
        data_metas = torch.from_numpy(data_metas)
        # 5. 计算相对位姿 (Relative Pose)
        # 计算从第 i 帧到第 i+1 帧的变换矩阵，提取平移和旋转作为 Pose Meta
        Pose_metas = []
        for i in range(max_return_len - 1):
            # Pose_1to2 = Pose2_inv @ Pose1
            Pose_1to2 = np.linalg.inv(Pose[i + 1]) @ Pose[i]
            Pose_t = Pose_1to2[:3, 3]
            Pose_r = Pose_1to2[:3, :3].flatten()
            Pose_meta = np.concatenate((Pose_t, Pose_r))
            Pose_metas.append(Pose_meta)
        Pose_metas = np.stack(Pose_metas).astype(np.float32)
        Pose_metas = torch.tensor(Pose_metas, dtype=torch.float)

        if self.return_token == False:
            return (
                data_occ,
                data_Bev,
                data_metas,
                Pose_metas,
            )
        return data_occ, data_Bev, data_metas, Pose_metas, tokens, data_Bev_ori

    def __len__(self):
        # 训练模式下扩充 epoch 长度，避免频繁重新加载 dataloader
        if self.training:
            return len(self.scene_names) * 40  # train 32 test 5
        else:
            return len(self.scene_names) * 5


class CustomDataset_wm_continuous(Dataset):
    """
    World Model 变体数据集。
    可能用于处理 Latent Space (Zmid) 的数据，逻辑与上面类似。
    """
    def __init__(self, imageset, gts_path, folder_a, folder_b, bev_ch_use=None, meta_num=1, Tframe=6):
        with open(imageset, "rb") as f:
            data = pickle.load(f)
        self.nusc_infos = data["infos"]
        self.scene_names = list(self.nusc_infos.keys())
        self.scene_lens = [len(self.nusc_infos[sn]) for sn in self.scene_names]

        self.gts_path = gts_path
        self.Zmid_root = folder_a # 存放 VAE 编码后的 Latent
        self.Bev_root = folder_b
        self.ch_use = bev_ch_use
        self.meta_num = meta_num
        self.Tframe = Tframe
        # with open("occ_token.pkl", 'rb') as f:
        #     self.token_dict=pickle.load(f)

    def __getitem__(self, index):

        scene_index = index % len(self.nusc_infos)
        scene_name = self.scene_names[scene_index]
        scene_len = self.scene_lens[scene_index]

        max_return_len = self.Tframe  # scene_len

        idx1 = np.random.randint(0, scene_len - max_return_len)
        # idx2 = idx1 + np.random.randint(1, max_return_len)

        # idx_s = [idx1,idx2]
        idx_s = list(range(idx1, idx1 + max_return_len))
        occs = []
        tokens = []

        Zmids = []   # 用于存放 latent
        Bevs = []
        occ_metas = []
        Pose = []
        for idx in idx_s:
            token = self.nusc_infos[scene_name][idx]["token"]
            tokens.append(token)
            # 读取 GT Occupancy
            label_file = os.path.join(self.gts_path, f"{scene_name}/{token}/labels.npz")
            label = np.load(label_file)
            occ = label["semantics"]
            occs.append(occ)

            # Zmid_file = os.path.join(self.Zmid_root, f"{token}.npz")
            # Zmid = np.load(Zmid_file)
            # Zmid = Zmid["arr_0"]
            # Zmids.append(Zmid)
            # 读取 BEV
            Bev_file = os.path.join(self.Bev_root, f"{token}.npz")
            Bev = np.load(Bev_file)
            Bev = Bev["arr_0"]
            if self.ch_use:
                Bev = nBEV1(Bev, self.ch_use)
            Bevs.append(Bev)

            c_score = cal_occ_meta(occ, self.meta_num)
            occ_metas.append(c_score)
            # 计算位姿 (略，同上)
            info = self.nusc_infos[scene_name][idx]
            ego2global_translation = info["ego2global_translation"]
            ego2global_rotation = info["ego2global_rotation"]
            ego2global = np.eye(4)
            ego2global[:3, :3] = Quaternion(ego2global_rotation).rotation_matrix
            ego2global[:3, 3] = np.array(ego2global_translation).T

            lidar2ego_r = Quaternion(info["lidar2ego_rotation"]).rotation_matrix
            lidar2ego = np.eye(4)
            lidar2ego[:3, :3] = lidar2ego_r
            lidar2ego[:3, 3] = np.array(info["lidar2ego_translation"]).T

            lidar2global = ego2global @ lidar2ego
            Pose.append(lidar2global)

        data_occ = np.stack(occs).astype(np.int64)
        data_occ = torch.from_numpy(data_occ)

        data_Z = None
        # data_Z = np.stack(Zmids)
        # data_Z = torch.from_numpy(data_Z)

        data_Bev = np.stack(Bevs).astype(np.float32)
        data_Bev = torch.from_numpy(data_Bev)
        data_Bev = torch.rot90(data_Bev, k=1, dims=(2, 3))
        data_Bev = torch.flip(data_Bev, dims=[2])

        data_metas = np.stack(occ_metas).astype(np.float32)
        data_metas = torch.from_numpy(data_metas)
        # 计算相对位姿 (略，同上)
        Pose_metas = []
        for i in range(max_return_len - 1):
            Pose_1to2 = np.linalg.inv(Pose[i + 1]) @ Pose[i]
            Pose_t = Pose_1to2[:3, 3]
            Pose_r = Pose_1to2[:3, :3].flatten()
            Pose_meta = np.concatenate((Pose_t, Pose_r))
            Pose_metas.append(Pose_meta)
        Pose_metas = np.stack(Pose_metas).astype(np.float32)
        Pose_metas = torch.tensor(Pose_metas, dtype=torch.float)

        return data_Z, data_Bev, data_occ, data_metas, Pose_metas

    def __len__(self):
        return len(self.scene_names) * 32
        # return len(self.scene_names) * 5


class CustomDataset_Tframe_12hz(Dataset):
    """
    12Hz 高频数据集加载器。
    用于加载插值后的高频数据，通常用于测试/评估。
    支持 Clip（片段）模式构建。
    """
    def __init__(
        self,
        imageset,
        occ_base_path, 
        folder_b,      
        bev_ch_use=None,
        meta_num=1,
        Tframe=8,
        training=False,
        use_clip=False, 
        return_token=False,
    ):
        with open(imageset, "rb") as f:
            data = pickle.load(f)
        self.nusc_infos = data["infos"]
        # self.scene_names = list(self.nusc_infos.keys())
        # self.scene_lens = [len(self.nusc_infos[sn]) for sn in self.scene_names]

        self.occ_base_path = occ_base_path
        self.Bev_root = folder_b
        self.ch_use = bev_ch_use
        self.meta_num = meta_num
        self.Tframe = Tframe
        self.return_len = Tframe
        self.return_token = return_token
        # self.training = training
        # with open("occ_token.pkl", 'rb') as f:
        #     self.token_dict=pickle.load(f)
        self.start_on_keyframe = True
        self.start_on_firstframe = False

        self.use_clip = use_clip
        if use_clip:
            # 使用新的 clip 构建逻辑
            # self.clip_infos=self.build_clips(self.nusc_infos,data['scene_tokens'])
            self.clip_infos = self.build_clips_new(self.nusc_infos, data["scene_tokens"], Tframe)
        else:
            self.get_scene_len(self.nusc_infos, data["scene_tokens"])

    # def fliter_clips(self,clip):
    #     for frame in clip:
    #         token = self.nusc_infos[frame]['token']
    #         if os.path.exists(f"{self.occ_base_path}/{token}.npy")==False:
    #             return 0
    #     return 1

    def get_scene_len(self, data_infos, scene_tokens):
        """如果不使用 clip，则预处理每个场景的长度和索引映射"""
        self.token_data_dict = {item["token"]: idx for idx, item in enumerate(data_infos)}
        scene_lens = []
        scene_infos = []
        for scene in scene_tokens:
            scene_lens.append(len(scene))
            scene_token_idx = [self.token_data_dict[token] for token in scene]
            scene_infos.append(scene_token_idx)
        self.scene_lens = scene_lens
        self.scene_infos = scene_infos

    def build_clips(self, data_infos, scene_tokens):
        """Since the order in self.data_infos may change on loading, we
        calculate the index for clips after loading.
        旧的 clip 构建逻辑：滑动窗口切分
        Args:
            data_infos (list of dict): loaded data_infos
            scene_tokens (2-dim list of str): 2-dim list for tokens to each
            scene

        Returns:
            2-dim list of int: int is the index in self.data_infos
        """
        self.token_data_dict = {item["token"]: idx for idx, item in enumerate(data_infos)}
        all_clips = []
        for scene in scene_tokens:
            for start in range(len(scene) - self.return_len + 1):
                # 简单的过滤逻辑：只从关键帧开始
                if self.start_on_keyframe and ";" in scene[start]:
                    continue  # this is not a keyframe 不是 keyframe
                if self.start_on_keyframe and len(scene[start]) >= 33:
                    continue  # this is not a keyframe 不是 keyframe
                clip = [self.token_data_dict[token] for token in scene[start : start + self.return_len]]
                # if self.fliter_clips(clip)==0:
                #     continue
                all_clips.append(clip)
                if self.start_on_firstframe:
                    break
        # logging.info(f"[{self.__class__.__name__}] Got {len(scene_tokens)} "
        #              f"continuous scenes. Cut into {self.video_length}-clip, "
        #              f"which has {len(all_clips)} in total.")
        return all_clips

    def build_clips_new(self, data_infos, scene_tokens, Tframe):
        """
        新的 clip 构建逻辑：不重叠或按步长切分。
        """
        def generate_list(m, Tframe=5):
            result = []
            # 按 Tframe 步长进行切分，互不重叠
            for i in range(0, m - Tframe + 1, Tframe):
                result.append(i)
            # 确保处理最后一段
            if m % Tframe != 0:
                result.append(m - Tframe)
            return result

        self.token_data_dict = {item["token"]: idx for idx, item in enumerate(data_infos)}
        all_clips = []
        for scene in scene_tokens:
            m = len(scene)
            gen_start = generate_list(m, Tframe)
            # print(m,gen_start)
            for start in gen_start:
                # 获取该 clip 内的所有 token 索引
                clip = [self.token_data_dict[token] for token in scene[start : start + Tframe]]
                all_clips.append(clip)
        # logging.info(f"[{self.__class__.__name__}] Got {len(scene_tokens)} "
        #              f"continuous scenes. Cut into {self.video_length}-clip, "
        #              f"which has {len(all_clips)} in total.")
        return all_clips

    def __getitem__(self, index):

        max_return_len = self.Tframe
        if self.use_clip:
            # 直接获取构建好的 clip (包含一组 frame indices)
            clip = self.clip_infos[index]

        else:
            # 随机采样模式
            scene_index = index % len(self.scene_lens)
            scene_clip = self.scene_infos[scene_index]
            scene_len = self.scene_lens[scene_index]
            # scene_name = self.scene_names[scene_index]
            # scene_len = self.scene_lens[scene_index]
            # max_return_len=self.Tframe#scene_len

            if self.Tframe == 0:
                clip = scene_clip
                max_return_len = scene_len
            else:
                idx1 = np.random.randint(0, scene_len - self.Tframe)
                clip = scene_clip[idx1 : idx1 + self.Tframe]

        # print(clip)
        occs = []
        tokens = []

        Bevs = []
        occ_metas = []
        Pose = []
        Bevs_ori = []
        for frame in clip:
            token = self.nusc_infos[frame]["token"]
            tokens.append(token)
            # label_file = os.path.join(self.gts_path, f'{scene_name}/{token}/labels.npz')
            # label = np.load(label_file)
            # occ = label['semantics']
            # occ = np.load(f"{self.occ_base_path}/{token}.npy")
            # 1. 读取 Occupancy
            # 使用专用的 read_occ_oss 函数读取
            occ = read_occ_oss(token, self.occ_base_path, self.nusc_infos[frame])
            # 将 0 (empty) 映射为 17 (通常用于忽略或特殊类别)
            occ[occ == 0] = 17
            # print(occ.shape)
            occs.append(occ)
            # 2. 读取 BEV Map
            bevmap_path = os.path.join(self.Bev_root, token + ".npz")
            # 注意：这里使用 allow_pickle=True 并指定 encoding='bytes'，应对 numpy 版本兼容性
            layout = np.load(open(bevmap_path, "rb"), encoding="bytes", allow_pickle=True)
            Bev = layout["bev_map"]

            # Bev_file =  os.path.join(self.Bev_root, f'{token}.npz')
            # Bev = np.load(Bev_file)
            # Bev = Bev['bev_map']#[:,::4,::4] # 18,200,200

            Bevs_ori.append(Bev)
            if self.ch_use:
                Bev = nBEV1(Bev, self.ch_use)
            Bevs.append(Bev)
            # 3. Meta 计算
            c_score = cal_occ_meta(occ, self.meta_num)
            occ_metas.append(c_score)
            # 4. 位姿计算
            info = self.nusc_infos[frame]
            ego2global_translation = info["ego2global_translation"]
            ego2global_rotation = info["ego2global_rotation"]
            ego2global = np.eye(4)
            ego2global[:3, :3] = Quaternion(ego2global_rotation).rotation_matrix
            ego2global[:3, 3] = np.array(ego2global_translation).T

            lidar2ego_r = Quaternion(info["lidar2ego_rotation"]).rotation_matrix
            lidar2ego = np.eye(4)
            lidar2ego[:3, :3] = lidar2ego_r
            lidar2ego[:3, 3] = np.array(info["lidar2ego_translation"]).T

            lidar2global = ego2global @ lidar2ego
            Pose.append(lidar2global)

        # BEV 处理：注意这里的旋转逻辑与 Continuous 类不同
        # k=-1 表示顺时针旋转90度
        data_occ = np.stack(occs).astype(np.int64)
        data_occ = torch.from_numpy(data_occ)

        data_Bev = np.stack(Bevs).astype(np.float32)
        data_Bev = torch.from_numpy(data_Bev)
        data_Bev = torch.rot90(data_Bev, k=-1, dims=(2, 3))

        # data_Bev = torch.flip(data_Bev, dims=[1])

        data_Bev_ori = np.stack(Bevs_ori)
        data_Bev_ori = torch.from_numpy(data_Bev_ori)
        data_Bev_ori = torch.flip(data_Bev_ori, dims=[2])
        # data_Bev_ori = torch.rot90(data_Bev_ori, k=-1, dims=(2, 3))

        data_metas = np.stack(occ_metas).astype(np.float32)
        data_metas = torch.from_numpy(data_metas)
        # 相对位姿计算
        Pose_metas = []
        for i in range(max_return_len - 1):
            Pose_1to2 = np.linalg.inv(Pose[i + 1]) @ Pose[i]
            Pose_t = Pose_1to2[:3, 3]
            Pose_r = Pose_1to2[:3, :3].flatten()
            Pose_meta = np.concatenate((Pose_t, Pose_r))
            Pose_metas.append(Pose_meta)
        Pose_metas = np.stack(Pose_metas).astype(np.float32)
        Pose_metas = torch.tensor(Pose_metas, dtype=torch.float)

        if self.return_token == False:
            return data_occ, data_Bev, data_metas, Pose_metas
        return data_occ, data_Bev, data_metas, Pose_metas, tokens, data_Bev_ori

    def __len__(self):
        if self.use_clip:
            return len(self.clip_infos)
        else:
            return len(self.scene_lens)  # training


    
class CustomDataset_Tframe_12hz_NTGM(Dataset):
    """
    [新增类] 专为 NTGM (Novel Trajectory Generation Module) 设计的数据加载器。
    基于 CustomDataset_Tframe_12hz 修改，增加了 GT Boxes 和 Location 等元数据的返回，
    用于支持轨迹生成的安全性检查 (Safety Check)。
    """
    def __init__(
        self,
        imageset,
        occ_base_path,
        folder_b,
        bev_ch_use=None,
        meta_num=1,
        Tframe=8,
        training=False,
        use_clip=False,
        return_token=False,
    ):
        # --- 初始化逻辑保持不变 ---
        with open(imageset, "rb") as f:
            data = pickle.load(f)
        self.nusc_infos = data["infos"]

        self.occ_base_path = occ_base_path
        self.Bev_root = folder_b
        self.ch_use = bev_ch_use
        self.meta_num = meta_num
        self.Tframe = Tframe
        self.return_len = Tframe
        self.return_token = return_token
        self.start_on_keyframe = True
        self.start_on_firstframe = False

        self.use_clip = use_clip
        if use_clip:
            self.clip_infos = self.build_clips_new(self.nusc_infos, data["scene_tokens"], Tframe)
        else:
            self.get_scene_len(self.nusc_infos, data["scene_tokens"])

    # --- 复用原有的辅助函数 ---
    def get_scene_len(self, data_infos, scene_tokens):
        self.token_data_dict = {item["token"]: idx for idx, item in enumerate(data_infos)}
        scene_lens = []
        scene_infos = []
        for scene in scene_tokens:
            scene_lens.append(len(scene))
            scene_token_idx = [self.token_data_dict[token] for token in scene]
            scene_infos.append(scene_token_idx)
        self.scene_lens = scene_lens
        self.scene_infos = scene_infos

    def build_clips_new(self, data_infos, scene_tokens, Tframe):
        def generate_list(m, Tframe=5):
            result = []
            for i in range(0, m - Tframe + 1, Tframe):
                result.append(i)
            if m % Tframe != 0:
                result.append(m - Tframe)
            return result

        self.token_data_dict = {item["token"]: idx for idx, item in enumerate(data_infos)}
        all_clips = []
        for scene in scene_tokens:
            m = len(scene)
            gen_start = generate_list(m, Tframe)
            for start in gen_start:
                clip = [self.token_data_dict[token] for token in scene[start : start + Tframe]]
                all_clips.append(clip)
        return all_clips

    def __getitem__(self, index):
        # --- 采样逻辑保持不变 ---
        max_return_len = self.Tframe
        if self.use_clip:
            clip = self.clip_infos[index]
        else:
            scene_index = index % len(self.scene_lens)
            scene_clip = self.scene_infos[scene_index]
            scene_len = self.scene_lens[scene_index]
            if self.Tframe == 0:
                clip = scene_clip
                max_return_len = scene_len
            else:
                idx1 = np.random.randint(0, scene_len - self.Tframe)
                clip = scene_clip[idx1 : idx1 + self.Tframe]

        occs = []
        tokens = []
        Bevs = []
        occ_metas = []
        Pose = []
        Bevs_ori = []
        
        # [新增] 用于存储元数据的列表
        nusc_meta_list = []

        for frame in clip:
            info = self.nusc_infos[frame]
            token = info["token"]
            tokens.append(token)

            # 1. 读取 Occupancy
            occ = read_occ_oss(token, self.occ_base_path, info)
            occ[occ == 0] = 17
            occs.append(occ)

            # 2. 读取 BEV Map
            bevmap_path = os.path.join(self.Bev_root, token + ".npz")
            layout = np.load(open(bevmap_path, "rb"), encoding="bytes", allow_pickle=True)
            Bev = layout["bev_map"]
            Bevs_ori.append(Bev)
            if self.ch_use:
                Bev = nBEV1(Bev, self.ch_use)
            Bevs.append(Bev)

            # 3. Meta 计算
            c_score = cal_occ_meta(occ, self.meta_num)
            occ_metas.append(c_score)

            # 4. 位姿计算
            ego2global_translation = info["ego2global_translation"]
            ego2global_rotation = info["ego2global_rotation"]
            ego2global = np.eye(4)
            ego2global[:3, :3] = Quaternion(ego2global_rotation).rotation_matrix
            ego2global[:3, 3] = np.array(ego2global_translation).T

            lidar2ego_r = Quaternion(info["lidar2ego_rotation"]).rotation_matrix
            lidar2ego = np.eye(4)
            lidar2ego[:3, :3] = lidar2ego_r
            lidar2ego[:3, 3] = np.array(info["lidar2ego_translation"]).T

            lidar2global = ego2global @ lidar2ego
            Pose.append(lidar2global)

            # [新增] 5. 收集 NTGM 所需的元数据
            # 注意：这里我们收集原始数据，不做坐标转换，转换逻辑交给下游的 prepare_input_for_scene 处理
            meta_data = {
                'token': token,
                'location': info['location'],
                'scene_token': info.get('scene_token', ''), # 确保有 scene_token
                'gt_boxes': info['gt_boxes'],         # (N, 7) or (N, 9) numpy array
                'gt_names': info['gt_names'],
                'gt_velocity': info.get('gt_velocity', np.zeros((len(info['gt_boxes']), 2))),
                'ego2global_translation': info['ego2global_translation'],
                'ego2global_rotation': info['ego2global_rotation'],
                'lidar2ego_translation': info['lidar2ego_translation'],
                'lidar2ego_rotation': info['lidar2ego_rotation'],
                'cams': info.get('cams', {}) # 获取相机外参信息
            }
            nusc_meta_list.append(meta_data)

        # Tensor 转换与增强
        data_occ = np.stack(occs).astype(np.int64)
        data_occ = torch.from_numpy(data_occ)

        data_Bev = np.stack(Bevs).astype(np.float32)
        data_Bev = torch.from_numpy(data_Bev)
        data_Bev = torch.rot90(data_Bev, k=-1, dims=(2, 3))

        data_Bev_ori = np.stack(Bevs_ori)
        data_Bev_ori = torch.from_numpy(data_Bev_ori)
        data_Bev_ori = torch.flip(data_Bev_ori, dims=[2])

        data_metas = np.stack(occ_metas).astype(np.float32)
        data_metas = torch.from_numpy(data_metas)

        # 相对位姿计算
        Pose_metas = []
        for i in range(max_return_len - 1):
            Pose_1to2 = np.linalg.inv(Pose[i + 1]) @ Pose[i]
            Pose_t = Pose_1to2[:3, 3]
            Pose_r = Pose_1to2[:3, :3].flatten()
            Pose_meta = np.concatenate((Pose_t, Pose_r))
            Pose_metas.append(Pose_meta)
        Pose_metas = np.stack(Pose_metas).astype(np.float32)
        Pose_metas = torch.tensor(Pose_metas, dtype=torch.float)

        # [修改] 返回值中增加 nusc_meta_list
        if self.return_token == False:
            # 注意：如果原有逻辑调用了这个分支，这里修改可能会影响。
            # 但既然是为了 NTGM 新建的类，我们假设调用方会适配这个新返回。
            return data_occ, data_Bev, data_metas, Pose_metas, nusc_meta_list
        
        return data_occ, data_Bev, data_metas, Pose_metas, tokens, data_Bev_ori, nusc_meta_list

    def __len__(self):
        if self.use_clip:
            return len(self.clip_infos)
        else:
            return len(self.scene_lens)



class CustomDataset_Tframe_12hz_novel(Dataset):
    """
    12Hz 高频数据集加载器。
    用于加载插值后的高频数据，通常用于测试/评估。
    支持 Clip（片段）模式构建。
    """
    def __init__(
        self,
        imageset,
        occ_base_path, 
        folder_b,      
        bev_ch_use=None,
        meta_num=1,
        Tframe=8,
        training=False,
        use_clip=False, 
        return_token=False,
    ):
        with open(imageset, "rb") as f:
            data = pickle.load(f)
        self.nusc_infos = data["infos"]
        # self.scene_names = list(self.nusc_infos.keys())
        # self.scene_lens = [len(self.nusc_infos[sn]) for sn in self.scene_names]

        self.occ_base_path = occ_base_path
        self.Bev_root = folder_b
        self.ch_use = bev_ch_use
        self.meta_num = meta_num
        self.Tframe = Tframe
        self.return_len = Tframe
        self.return_token = return_token
        # self.training = training
        # with open("occ_token.pkl", 'rb') as f:
        #     self.token_dict=pickle.load(f)
        self.start_on_keyframe = True
        self.start_on_firstframe = False

        self.use_clip = use_clip
        if use_clip:
            # 使用新的 clip 构建逻辑
            # self.clip_infos=self.build_clips(self.nusc_infos,data['scene_tokens'])
            self.clip_infos = self.build_clips_new(self.nusc_infos, data["scene_tokens"], Tframe)
        else:
            self.get_scene_len(self.nusc_infos, data["scene_tokens"])

    # def fliter_clips(self,clip):
    #     for frame in clip:
    #         token = self.nusc_infos[frame]['token']
    #         if os.path.exists(f"{self.occ_base_path}/{token}.npy")==False:
    #             return 0
    #     return 1

    def get_scene_len(self, data_infos, scene_tokens):
        """如果不使用 clip，则预处理每个场景的长度和索引映射"""
        self.token_data_dict = {item["token"]: idx for idx, item in enumerate(data_infos)}
        scene_lens = []
        scene_infos = []
        for scene in scene_tokens:
            scene_lens.append(len(scene))
            scene_token_idx = [self.token_data_dict[token] for token in scene]
            scene_infos.append(scene_token_idx)
        self.scene_lens = scene_lens
        self.scene_infos = scene_infos

    def build_clips(self, data_infos, scene_tokens):
        """Since the order in self.data_infos may change on loading, we
        calculate the index for clips after loading.
        旧的 clip 构建逻辑：滑动窗口切分
        Args:
            data_infos (list of dict): loaded data_infos
            scene_tokens (2-dim list of str): 2-dim list for tokens to each
            scene

        Returns:
            2-dim list of int: int is the index in self.data_infos
        """
        self.token_data_dict = {item["token"]: idx for idx, item in enumerate(data_infos)}
        all_clips = []
        for scene in scene_tokens:
            for start in range(len(scene) - self.return_len + 1):
                # 简单的过滤逻辑：只从关键帧开始
                if self.start_on_keyframe and ";" in scene[start]:
                    continue  # this is not a keyframe 不是 keyframe
                if self.start_on_keyframe and len(scene[start]) >= 33:
                    continue  # this is not a keyframe 不是 keyframe
                clip = [self.token_data_dict[token] for token in scene[start : start + self.return_len]]
                # if self.fliter_clips(clip)==0:
                #     continue
                all_clips.append(clip)
                if self.start_on_firstframe:
                    break
        # logging.info(f"[{self.__class__.__name__}] Got {len(scene_tokens)} "
        #              f"continuous scenes. Cut into {self.video_length}-clip, "
        #              f"which has {len(all_clips)} in total.")
        return all_clips

    def build_clips_new(self, data_infos, scene_tokens, Tframe):
        """
        新的 clip 构建逻辑：不重叠或按步长切分。
        """
        def generate_list(m, Tframe=5):
            result = []
            # 按 Tframe 步长进行切分，互不重叠
            for i in range(0, m - Tframe + 1, Tframe):
                result.append(i)
            # 确保处理最后一段
            if m % Tframe != 0:
                result.append(m - Tframe)
            return result

        self.token_data_dict = {item["token"]: idx for idx, item in enumerate(data_infos)}
        all_clips = []
        for scene in scene_tokens:
            m = len(scene)
            gen_start = generate_list(m, Tframe)
            # print(m,gen_start)
            for start in gen_start:
                # 获取该 clip 内的所有 token 索引
                clip = [self.token_data_dict[token] for token in scene[start : start + Tframe]]
                all_clips.append(clip)
        # logging.info(f"[{self.__class__.__name__}] Got {len(scene_tokens)} "
        #              f"continuous scenes. Cut into {self.video_length}-clip, "
        #              f"which has {len(all_clips)} in total.")
        return all_clips

    def __getitem__(self, index):

        max_return_len = self.Tframe
        if self.use_clip:
            # 直接获取构建好的 clip (包含一组 frame indices)
            clip = self.clip_infos[index]

        else:
            # 随机采样模式
            scene_index = index % len(self.scene_lens)
            scene_clip = self.scene_infos[scene_index]
            scene_len = self.scene_lens[scene_index]
            # scene_name = self.scene_names[scene_index]
            # scene_len = self.scene_lens[scene_index]
            # max_return_len=self.Tframe#scene_len

            if self.Tframe == 0:
                clip = scene_clip
                max_return_len = scene_len
            else:
                idx1 = np.random.randint(0, scene_len - self.Tframe)
                clip = scene_clip[idx1 : idx1 + self.Tframe]

        # print(clip)
        occs = []
        tokens = []
        Bevs = []
        occ_metas = []
        file_pose_metas = []
        Bevs_ori = []

        for frame in clip:
            token = self.nusc_infos[frame]["token"]
            tokens.append(token)
            # label_file = os.path.join(self.gts_path, f'{scene_name}/{token}/labels.npz')
            # label = np.load(label_file)
            # occ = label['semantics']
            # occ = np.load(f"{self.occ_base_path}/{token}.npy")
            # 1. 读取 Occupancy
            # 使用专用的 read_occ_oss 函数读取
            occ = read_occ_oss(token, self.occ_base_path, self.nusc_infos[frame])
            # 将 0 (empty) 映射为 17 (通常用于忽略或特殊类别)
            occ[occ == 0] = 17
            # print(occ.shape)
            occs.append(occ)
            # 2. 读取 BEV Map
            bevmap_path = os.path.join(self.Bev_root, token + ".npz")
            # 注意：这里使用 allow_pickle=True 并指定 encoding='bytes'，应对 numpy 版本兼容性
            layout = np.load(open(bevmap_path, "rb"), encoding="bytes", allow_pickle=True)
            Bev = layout["bev_map"]
            p_meta = layout['pose_meta']
            file_pose_metas.append(p_meta)
            # Bev_file =  os.path.join(self.Bev_root, f'{token}.npz')
            # Bev = np.load(Bev_file)
            # Bev = Bev['bev_map']#[:,::4,::4] # 18,200,200

            Bevs_ori.append(Bev)
            if self.ch_use:
                Bev = nBEV1(Bev, self.ch_use)
            Bevs.append(Bev)
            # 3. Meta 计算
            c_score = cal_occ_meta(occ, self.meta_num)
            occ_metas.append(c_score)

        # BEV 处理：注意这里的旋转逻辑与 Continuous 类不同
        # k=-1 表示顺时针旋转90度
        data_occ = np.stack(occs).astype(np.int64)
        data_occ = torch.from_numpy(data_occ)

        data_Bev = np.stack(Bevs).astype(np.float32)
        data_Bev = torch.from_numpy(data_Bev)
        data_Bev = torch.rot90(data_Bev, k=-1, dims=(2, 3))

        # data_Bev = torch.flip(data_Bev, dims=[1])

        data_Bev_ori = np.stack(Bevs_ori)
        data_Bev_ori = torch.from_numpy(data_Bev_ori)
        data_Bev_ori = torch.flip(data_Bev_ori, dims=[2])
        # data_Bev_ori = torch.rot90(data_Bev_ori, k=-1, dims=(2, 3))

        data_metas = np.stack(occ_metas).astype(np.float32)
        data_metas = torch.from_numpy(data_metas)
        Pose_metas_np = np.stack(file_pose_metas[:max_return_len - 1]).astype(np.float32)
        Pose_metas = torch.tensor(Pose_metas_np, dtype=torch.float)


        if self.return_token == False:
            return data_occ, data_Bev, data_metas, Pose_metas
        return data_occ, data_Bev, data_metas, Pose_metas, tokens, data_Bev_ori

    def __len__(self):
        if self.use_clip:
            return len(self.clip_infos)
        else:
            return len(self.scene_lens)  # training
