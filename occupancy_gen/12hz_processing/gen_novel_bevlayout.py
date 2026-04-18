"""
gen_novel_bevlayout.py

功能描述：
这是 NTGM (Novel Trajectory Generation Module) 流程的第一步。
它读取 nuScenes 数据，生成全新的“反事实”轨迹（如强制左变道），并基于新轨迹重新投影高精地图（HDMap），
生成对应的 BEV Layout 文件 (.npz)。这些文件将作为后续 Video/LiDAR 生成模型的输入条件。

核心逻辑差异（对比 save_bevlayout_12hz.py）：
1. 数据加载：使用 CustomDataset_Tframe_12hz_NTGM 以获取用于安全检查的元数据。
2. 轨迹生成：调用 get_interp_novel_trajectories 生成符合物理规律的新轨迹。
3. 地图投影：get_map_info 函数增强，支持传入 override_ego_pose 以基于新位姿绘图。
4. 处理流程：按 Scene（场景）为单位进行批处理，而非按 Frame（帧）随机读取。
"""

import argparse
import os
import pickle
import numpy as np
from mmdet3d.structures.bbox_3d import Box3DMode, LiDARInstance3DBoxes
from nuscenes.map_expansion.map_api import NuScenesMap
from PIL import Image, ImageDraw
from pyquaternion import Quaternion
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
import torch
from occupancy_gen.utils.trajectory_generator import get_interp_novel_trajectories, prepare_input_for_scene
from occupancy_gen.dataload_util import CustomDataset_Tframe_12hz_NTGM

class nuScenesSceneDatasetLidar_12hz_saveBEV_NTGM(Dataset):
    def __init__(
        self,
        # occ_base_path,
        # return_len,
        # offset,
        imageset="train",       # pkl 信息文件路径
        nusc=None,
        nusc_dataroot=None,     # NuScenes 数据集根目录
        times=5,
        test_mode=False,
        input_dataset="gts",
        output_dataset="gts",
        s_p=0,                  # 起始索引 (Start Point)
        e_p=165280,             # 结束索引 (End Point)
    ):
        # 加载预处理好的 pickle 文件，其中包含了数据集的样本信息
        with open(imageset, "rb") as f:
            data = pickle.load(f)
        # 根据传入的起始和结束位置截取数据
        self.nusc_infos = data["infos"][s_p:e_p]
        # self.scene_names = list(self.nusc_infos.keys())
        # self.scene_lens = [len(self.nusc_infos[sn]) for sn in self.scene_names]
        # self.occ_base_path = occ_base_path
        # self.return_len = return_len
        # self.offset = offset
        # self.nusc = nusc

        # self.nusc = NuScenes(version='advanced_12Hz_trainval', dataroot=nusc_dataroot, verbose=True)
        self.maps = {}
        # NuScenes 数据集包含的4个地点，需要分别加载对应的地图 API
        LOCATIONS = ["singapore-onenorth", "singapore-hollandvillage", "singapore-queenstown", "boston-seaport"]
        for location in LOCATIONS:
            self.maps[location] = NuScenesMap(nusc_dataroot, location)
        # 定义静态地图元素的类别 (8类)
        self.classes = [
            "drivable_area",
            "ped_crossing",
            "walkway",
            "stop_line",
            "carpark_area",
            "road_divider",
            "lane_divider",
            "road_block",
        ]
        # 定义动态物体的类别 (10类)
        self.object_classes = [
            "car",
            "truck",
            "construction_vehicle",
            "bus",
            "trailer",
            "barrier",
            "motorcycle",
            "bicycle",
            "pedestrian",
            "traffic_cone",
        ]
        self.times = times
        self.test_mode = test_mode
        # 配置相关参数
        assert input_dataset in ["gts", "tpv_dense", "tpv_sparse"]
        assert (
            output_dataset == "gts"
        ), f"only used for evaluation, output_dataset should be gts, but got {output_dataset}"
        self.input_dataset = input_dataset
        self.output_dataset = output_dataset

        self.with_velocity = True # 是否包含速度信息
        self.with_attr = True
        self.box_mode_3d = Box3DMode.LIDAR # 使用 LiDAR 坐标系下的 Box

        # 定义 BEV 空间的范围 (米) 和分辨率 (米/像素)
        # xbound=[-50,50,0.125]
        # ybound=[-50,50,0.125]
        # xbound = [-40, 40, 0.4]
        # ybound = [-40, 40, 0.4]
        xbound = [-50, 50, 0.5]
        ybound = [-50, 50, 0.5]
        patch_h = ybound[1] - ybound[0]
        patch_w = xbound[1] - xbound[0]
        # 计算画布的像素尺寸: 80 / 0.4 = 200
        canvas_h = int(patch_h / ybound[2])
        canvas_w = int(patch_w / xbound[2])
        self.patch_size = (patch_h, patch_w)
        self.canvas_size = (canvas_h, canvas_w)
        self.use_valid_flag = True

        # 定义从 LiDAR 物理坐标到 BEV 画布像素坐标的变换矩阵
        # 这是一个缩放和平移矩阵，将 (0,0) 移到画布中心
        self.lidar2canvas = np.array(
            [[canvas_h / patch_h, 0, canvas_h / 2], [0, canvas_w / patch_w, canvas_w / 2], [0, 0, 1]]
        )

        self.start_on_keyframe = True
        self.start_on_firstframe = False

        # self.clip_infos=self.build_clips(self.nusc_infos,data['scene_tokens'])

    def __len__(self):
        "Denotes the total number of samples返回样本总数"
        return len(self.nusc_infos)

    def __getitem__(self, index):
        """获取单个样本的数据"""
        # index = index % len(self.nusc_infos)
        # scene_name = self.scene_names[index]
        # scene_len = self.scene_lens[index]
        # # idx = np.random.randint(0, scene_len - self.return_len - self.offset + 1)
        # idx=0
        # self.return_len=scene_len

        metas = {}

        # for frame in clip:
        # 获取当前帧的 Token
        token = self.nusc_infos[index]["token"]
        # tokens.append(token)
        # occ = read_occ_HR(token,self.occ_base_path,self.quantize_size)
        # occs.append(occ)
        # 1. 获取标注信息 (GT Bounding Boxes 等)
        metas.update(self.get_meta_info(index))

        # 2. 生成 BEV 地图 (包含静态地图掩码和投影后的动态物体掩码)
        bevmap = self.get_map_info(metas, index)

        # bevmaps.append(bevmap)

        # metas.update(scene_token=tokens)
        # input_occs = np.stack(occs).astype(np.int64)

        # bevmaps= np.stack(bevmaps).astype(bool)

        # # train vqvae_4  for bev layout

        # for i in range(self.return_len + self.offset):
        # token = self.nusc_infos[scene_name][idx + i]['token']
        # bevmap.update(scene_token=token)
        # bevmap.update(self.get_map_info(metas,scene_name,idx+i) )

        return bevmap, token

    # def get_meta_data(self, scene_name, idx):
    #     gt_modes = []
    #     xys = []
    #     for i in range(self.return_len + self.offset):
    #         xys.append(self.nusc_infos[scene_name][idx+i]['gt_ego_fut_trajs'][0]) #1*2
    #         gt_modes.append(self.nusc_infos[scene_name][idx+i]['pose_mode'])
    #     xys = np.asarray(xys)
    #     gt_modes = np.asarray(gt_modes)
    #     return {'rel_poses': xys, 'gt_mode': gt_modes}

    def get_meta_info(self, idx):
        """Get annotation info according to the given index.根据索引获取 3D 标注信息"""
        # T = 6
        # idx = idx + self.return_len + self.offset - 1 - T
        info = self.nusc_infos[idx]
        fut_valid_flag = info["valid_flag"]
        # 过滤无效的框 (valid_flag 为 False 或 LiDAR 点数为 0)
        # filter out bbox containing no points
        if self.use_valid_flag:
            mask = info["valid_flag"]
        else:
            mask = info["num_lidar_pts"] > 0
        gt_bboxes_3d = info["gt_boxes"][mask]
        gt_names_3d = info["gt_names"][mask]
        # 将类别名称转换为索引 ID
        gt_labels_3d = []
        for cat in gt_names_3d:
            if cat in self.object_classes:
                gt_labels_3d.append(self.object_classes.index(cat))
            else:
                gt_labels_3d.append(-1)
                # print(f'Warning: {cat} not in CLASSES')
        gt_labels_3d = np.array(gt_labels_3d)

        # 处理速度信息
        if self.with_velocity:
            gt_velocity = info["gt_velocity"][mask]
            nan_mask = np.isnan(gt_velocity[:, 0])
            gt_velocity[nan_mask] = [0.0, 0.0]
            # 将速度拼接到 bbox 属性中 (x, y, z, dx, dy, dz, yaw, vx, vy)
            gt_bboxes_3d = np.concatenate([gt_bboxes_3d, gt_velocity], axis=-1)

        # the nuscenes box center is [0.5, 0.5, 0.5], we change it to be
        # the same as KITTI (0.5, 0.5, 0)
        # 转换 Box 格式:
        # NuScenes 原始中心在 [0.5, 0.5, 0.5] (几何中心)
        # 转换为 KITTI 风格 [0.5, 0.5, 0] (底部中心)，方便后续处理
        gt_bboxes_3d = LiDARInstance3DBoxes(
            gt_bboxes_3d, box_dim=gt_bboxes_3d.shape[-1], origin=(0.5, 0.5, 0)
        ).convert_to(self.box_mode_3d)

        anns_results = dict(
            gt_bboxes_3d=gt_bboxes_3d,
            gt_labels_3d=gt_labels_3d,
            gt_names=gt_names_3d,
            # attr_labels=attr_labels,
            fut_valid_flag=fut_valid_flag,
        )

        return anns_results

    def _project_dynamic_bbox(self, dynamic_mask, data):
        """We use PIL for projection, while CVT use cv2.
        将 3D Bounding Box 投影到 2D BEV 平面上并绘制 Mask。
        The results are slightly different due to anti-alias of line, but
        should be similar.
        """
        for cls_id, cls_name in enumerate(self.object_classes):
            # pick boxes筛选出当前类别的所有 Box
            cls_mask = data["gt_labels_3d"] == cls_id
            boxes = data["gt_bboxes_3d"][cls_mask]
            if len(boxes) < 1:
                continue
            # 获取 Box 底部的 4 个角点坐标 (LiDAR 坐标系)
            # boxes.corners 返回 (N, 8, 3), 选取索引 [0, 3, 7, 4] 构成底面
            # get coordinates on canvas. the order of points matters.
            bottom_corners_lidar = boxes.corners[:, [0, 3, 7, 4], :2]

            # 将 LiDAR 物理坐标转换为 画布像素坐标
            bottom_corners_canvas = np.dot(
                # np.pad(flipped_points, ((0, 0), (0, 0), (0, 1)),
                np.pad(bottom_corners_lidar.numpy(), ((0, 0), (0, 0), (0, 1)), constant_values=1.0),
                self.lidar2canvas.T,
            )[
                ..., :2
            ]  # N, 4, xy
            # draw
            # Mod !!!
            # 坐标修正: 这里似乎在做一种镜像翻转或者坐标系对齐的操作
            # 将多边形关于自身的中心点在 Y 轴方向翻转 (可能是为了适应 PIL 的坐标系或后续模型需求)
            points = bottom_corners_canvas
            centers = np.mean(points, axis=1, keepdims=True)
            points[:, :, 1] = 2 * centers[:, :, 1] - points[:, :, 1]
            bottom_corners_canvas = points
            # 使用 PIL 绘制多边形
            render = Image.fromarray(dynamic_mask[cls_id])
            draw = ImageDraw.Draw(render)
            for box in bottom_corners_canvas:
                draw.polygon(box.round().astype(np.int32).flatten().tolist(), fill=1)   # fill=1 表示将多边形区域填充为 1 (前景)
            # save# 更新 mask
            dynamic_mask[cls_id, :] = np.array(render)[:]
        return dynamic_mask

    def _project_dynamic(self, static_label, data):
        """for dynamic mask, one class per channel
        case 1: data is None, set all values to zeros
        生成动态物体的 Mask，并与静态地图 Mask 合并
        """
        # 初始化动态物体的 Mask, 形状 (10, H, W)
        # setup
        ch = len(self.object_classes)
        dynamic_mask = np.zeros((ch, *self.canvas_size), dtype=np.uint8)

        # if int, set ch=object_classes with all zeros; otherwise, project
        if data is not None:
            dynamic_mask = self._project_dynamic_bbox(dynamic_mask, data)
        # 调整维度顺序以匹配静态标签: (C, W, H) -> (C, H, W) 或类似对齐
        # 注意：这里的 transpose 取决于 canvas_size 的定义顺序
        # combine with static_label
        dynamic_mask = dynamic_mask.transpose(0, 2, 1)
        # 在通道维度 (axis=0) 拼接静态和动态 Mask
        combined_label = np.concatenate([static_label, dynamic_mask], axis=0)
        return combined_label

    # def get_image_info(self, scene_name, idx):
    #     T = 6
    #     idx = idx + self.return_len + self.offset - 1 - T
    #     info = self.nusc_infos[scene_name][idx]
    #     # import pdb; pdb.set_trace()
    #     input_dict = dict(
    #         sample_idx=info['token'],
    #         ego2global_translation = info['ego2global_translation'],
    #         ego2global_rotation = info['ego2global_rotation'],
    #     )
    #     f = 0.0055
    #     image_paths = []
    #     lidar2img_rts = []
    #     lidar2cam_rts = []
    #     cam_intrinsics = []
    #     cam_positions = []
    #     focal_positions = []

    #     lidar2ego_r = Quaternion(info['lidar2ego_rotation']).rotation_matrix
    #     lidar2ego = np.eye(4)
    #     lidar2ego[:3, :3] = lidar2ego_r
    #     lidar2ego[:3, 3] = np.array(info['lidar2ego_translation']).T
    #     ego2lidar = np.linalg.inv(lidar2ego)
    #     for cam_type, cam_info in info['cams'].items():
    #         image_paths.append(cam_info['data_path'])
    #         # obtain lidar to image transformation matrix
    #         lidar2cam_r = np.linalg.inv(cam_info['sensor2lidar_rotation'])
    #         lidar2cam_t = cam_info['sensor2lidar_translation'] @ lidar2cam_r.T
    #         lidar2cam_rt = np.eye(4)
    #         lidar2cam_rt[:3, :3] = lidar2cam_r.T
    #         lidar2cam_rt[3, :3] = -lidar2cam_t
    #         intrinsic = cam_info['cam_intrinsic']
    #         viewpad = np.eye(4)
    #         viewpad[:intrinsic.shape[0], :intrinsic.shape[1]] = intrinsic
    #         lidar2img_rt = (viewpad @ lidar2cam_rt.T)
    #         lidar2img_rts.append(lidar2img_rt)
    #         cam_intrinsics.append(viewpad)
    #         lidar2cam_rts.append(lidar2cam_rt.T)
    #         cam_intrinsics.append(viewpad)
    #         lidar2cam_rts.append(lidar2cam_rt.T)
    #         # import pdb; pdb.set_trace()
    #         ego2cam_r = np.linalg.inv(Quaternion(cam_info['sensor2ego_rotation']).rotation_matrix)
    #         ego2cam_t = cam_info['sensor2ego_translation'] @ ego2cam_r.T
    #         ego2cam_rt = np.eye(4)
    #         ego2cam_rt[:3, :3] = ego2cam_r.T
    #         ego2cam_rt[3, :3] = -ego2cam_t

    #         cam_position = np.linalg.inv(ego2cam_rt.T) @ np.array([0., 0., 0., 1.]).reshape([4, 1])
    #         focal_position = np.linalg.inv(ego2cam_rt.T) @ np.array([0., 0., f, 1.]).reshape([4, 1])
    #         #cam_position = np.linalg.inv(lidar2cam_rt.T) @ np.array([0., 0., 0., 1.]).reshape([4, 1])
    #         cam_positions.append(cam_position.flatten()[:3])
    #         #focal_position = np.linalg.inv(lidar2cam_rt.T) @ np.array([0., 0., f, 1.]).reshape([4, 1])
    #         focal_positions.append(focal_position.flatten()[:3])

    #     input_dict.update(
    #         dict(
    #             img_filename=image_paths,
    #             lidar2img=lidar2img_rts,
    #             cam_intrinsic=cam_intrinsics,
    #             lidar2cam=lidar2cam_rts,
    #             ego2lidar=ego2lidar,
    #             cam_positions=cam_positions,
    #             focal_positions=focal_positions,
    #             lidar2ego=lidar2ego,
    #         ))

    #     return input_dict

    def get_map_info(self, data, idx, override_ego_pose=None):
        """核心函数：生成包含地图和动态物体的 BEV 数据"""
        info = self.nusc_infos[idx]
        # --- 1. 计算坐标变换矩阵 ---
        # --- [新增] 位姿覆盖逻辑 ---
        if override_ego_pose is not None:
            # 如果传入了新轨迹位姿 (4x4 numpy matrix)，直接使用它
            # DriveDreamer4D 的核心：用假位姿骗过地图投影
            ego2global = override_ego_pose
        else:
            # 原有逻辑：使用 GT 位姿
            ego2global_translation = info["ego2global_translation"]
            ego2global_rotation = info["ego2global_rotation"]
            ego2global = np.eye(4)
            ego2global[:3, :3] = Quaternion(ego2global_rotation).rotation_matrix
            ego2global[:3, 3] = np.array(ego2global_translation).T
        # LiDAR -> Ego (自车)
        lidar2ego_r = Quaternion(info["lidar2ego_rotation"]).rotation_matrix
        lidar2ego = np.eye(4)
        lidar2ego[:3, :3] = lidar2ego_r
        lidar2ego[:3, 3] = np.array(info["lidar2ego_translation"]).T
        np.linalg.inv(lidar2ego)
        # LiDAR -> Global (全局)（矩阵相乘）
        lidar2global = ego2global @ lidar2ego

        # 获取 LiDAR 在全局坐标系下的位置和朝向
        map_pose = lidar2global[:2, 3]
        patch_box = (map_pose[0], map_pose[1], self.patch_size[0], self.patch_size[1])
        rotation = lidar2global[:3, :3]
        v = np.dot(rotation, np.array([1, 0, 0])) # 自车当前朝向向量
        yaw = np.arctan2(v[1], v[0])  # angle between v and x-axis
        patch_angle = yaw / np.pi * 180 # 转换为角度

        # --- 2. 映射类别名称到 NuScenes 地图图层 ---
        mappings = {}
        for name in self.classes:
            if name == "drivable_area*": # 这是一个特殊的处理，可能包含了路段和车道
                mappings[name] = ["road_segment", "lane"]
            elif name == "divider":
                mappings[name] = ["road_divider", "lane_divider"]
            else:
                mappings[name] = [name]

        layer_names = []
        for name in mappings:
            layer_names.extend(mappings[name])
        layer_names = list(set(layer_names))

        # cut semantics from nuscenesMap
        # sample_token=info["token"]
        # scene_token=self.nusc.field2token('scene', 'name', scene_name)
        # log_token= self.nusc.get('scene', scene_token[0])['log_token']
        # location = self.nusc.get('log', log_token)['location']
        # location = info["location"]
        # --- 3. 从 HD Map 获取静态掩码 ---
        location = self.nusc_infos[idx]["location"]
        # get_map_mask 会根据位置、旋转角和 patch 大小，返回指定图层的二进制 mask
        masks = self.maps[location].get_map_mask(
            patch_box=patch_box,
            patch_angle=patch_angle,
            layer_names=layer_names,
            canvas_size=self.canvas_size,
        )
        # masks = masks[:, ::-1, :].copy()
         # 转置以匹配后续处理的维度 (C, H, W)
        masks = masks.transpose(0, 2, 1)  # TODO why need transpose here?
        masks = masks.astype(np.bool)

        # here we handle possible combinations of semantics
        # --- 4. 整合静态类别 (处理一个类别对应多个图层的情况) ---
        num_classes = len(self.classes)
        labels = np.zeros((num_classes, *self.canvas_size), dtype=np.long)
        for k, name in enumerate(self.classes):
            for layer_name in mappings[name]:
                index = layer_names.index(layer_name)
                 # 使用逻辑 OR 操作合并图层
                labels[k, masks[index]] = 1

        # data={}
        bevmap = {}
        if self.object_classes is not None:
            bevmap["gt_masks_bev_static"] = labels
            # --- 5. 投影动态物体并合并 ---
            final_labels = self._project_dynamic(labels, data)
            # aux_labels = self._get_dynamic_aux(data)
            bevmap["gt_masks_bev"] = final_labels
            # data["gt_aux_bev"] = aux_labels
        else:
            bevmap["gt_masks_bev_static"] = labels
            bevmap["gt_masks_bev"] = labels

        # bevmap["gt_masks_bev"] = bevmap["gt_masks_bev"][:, ::-1, :].copy()

        return bevmap["gt_masks_bev"]
    
    # [新增] 在 nuScenesSceneDatasetLidar_12hz_saveBEV_NTGM 类内部添加
    def get_global_scene_map(self, scene_indices):
        """
        生成覆盖整个场景轨迹的静态全局地图。
        :param scene_indices: 该场景包含的所有帧索引列表
        """
        # 1. 计算场景包围盒 (Bounding Box)
        all_x, all_y = [], []
        for idx in scene_indices:
            info = self.nusc_infos[idx]
            trans = info["ego2global_translation"]
            all_x.append(trans[0])
            all_y.append(trans[1])
            
        min_x, max_x = min(all_x), max(all_x)
        min_y, max_y = min(all_y), max(all_y)
        
        # 增加一些 padding (例如四周各留 50米)
        padding = 50.0
        center_x = (min_x + max_x) / 2
        center_y = (min_y + max_y) / 2
        height = (max_y - min_y) + 2 * padding
        width = (max_x - min_x) + 2 * padding
        
        # 2. 构造 Patch Box
        # patch_box = (x, y, height, width)
        patch_box = (center_x, center_y, height, width)
        patch_angle = 0 # 全局地图通常不旋转，保持正北朝上
        
        # 3. 计算对应的 Canvas Size
        # 保持分辨率一致 (例如 0.5m/pixel)
        resolution = (self.patch_size[0] / self.canvas_size[0]) # 0.4 or 0.5
        canvas_h = int(height / resolution)
        canvas_w = int(width / resolution)
        
        # 4. 调用 API 绘图
        # 取任意一帧的 location 即可
        location = self.nusc_infos[scene_indices[0]]["location"]
        
        # 映射类别 (复用 self.classes)
        mappings = {}
        for name in self.classes:
            if name == "drivable_area*": mappings[name] = ["road_segment", "lane"]
            elif name == "divider": mappings[name] = ["road_divider", "lane_divider"]
            else: mappings[name] = [name]
        layer_names = list(set([l for m in mappings.values() for l in m]))

        masks = self.maps[location].get_map_mask(
            patch_box=patch_box,
            patch_angle=patch_angle,
            layer_names=layer_names,
            canvas_size=(canvas_h, canvas_w), # 动态尺寸
        )
        masks = masks.transpose(0, 2, 1).astype(np.bool)

        # 整合静态类别
        num_classes = len(self.classes)
        labels = np.zeros((num_classes, canvas_h, canvas_w), dtype=np.long)
        for k, name in enumerate(self.classes):
            for layer_name in mappings[name]:
                index = layer_names.index(layer_name)
                labels[k, masks[index]] = 1
                
        return labels, patch_box # 返回地图和对应的地理范围


def main():
    # --- 1. 参数解析配置 ---
    parser = argparse.ArgumentParser(description="Generate Novel BEV Layouts.")
    # 数据集路径配置
    parser.add_argument("--imageset", type=str, default="./data/nuscenes_mmdet3d-12Hz/nuscenes_mini_advanced_12Hz_infos_train.pkl")
    parser.add_argument("--nusc_dataroot", type=str, default="./data/nuscenes")
    # 输出保存路径
    parser.add_argument("--save_root", type=str, default="./data/bev_layout/12hz_200_200_mini_lane_left") 
    # 数据索引范围 (用于分布式生成或调试)
    parser.add_argument("--s_p", type=int, default=0)
    parser.add_argument("--e_p", type=int, default=999999)
    # [关键新增] 运行模式: 'local' (每帧切片) 或 'global' (全场景大图)
    parser.add_argument("--mode", type=str, default="local", choices=["local", "global"])
    # [关键新增] 轨迹类型: 指定生成什么样的假轨迹 (如左变道 change_lane_left)
    parser.add_argument("--traj_type", type=str, default="change_lane_left")
    args = parser.parse_args()


    # --- 2. 实例化工具类 ---
    # A. 实例化绘图器 (Generator)
    # 作用：负责调用 HDMap API，根据给定的位姿画图。
    # 我们使用刚刚修改过的 _NTGM 类，因为它支持 override_ego_pose 和 get_global_scene_map
    generator = nuScenesSceneDatasetLidar_12hz_saveBEV_NTGM(
        imageset=args.imageset, 
        nusc_dataroot=args.nusc_dataroot, 
        s_p=args.s_p, 
        e_p=args.e_p
    )
    # B. 实例化数据加载器 (Dataset)
    # 作用：负责提供每一帧的元数据 (GT Boxes, Location等)，用于轨迹生成的安全检查。
    # 注意：这里不需要 DataLoader 的 batch 功能，我们只把 dataset 当作一个列表来查数据。
    dataset = CustomDataset_Tframe_12hz_NTGM(
        imageset=args.imageset, 
        occ_base_path=None, # 生成BEV不需要读取Occupancy，设为None节省IO
        folder_b=None, 
        use_clip=False      # 关闭 Clip 模式，我们需要按 Scene 聚合
    )
    print(f"Start generating BEV layouts | Mode: {args.mode} | Traj: {args.traj_type}")
    os.makedirs(args.save_root, exist_ok=True)

    # --- 3. 场景聚合 (Scene Grouping) ---
    # 原因：12Hz pkl 的 info 中缺少 'scene_token' 字段，无法通过 info 聚类。
    # 解决：直接使用 dataset.scene_infos，它利用 pkl 顶层结构已经做好了分组。
    
    scene_groups = {}
    
    # dataset.scene_infos 是一个列表的列表: [[idx1, idx2...], [idx3, idx4...]]
    # 每个子列表代表一个场景包含的所有帧索引
    if hasattr(dataset, "scene_infos"):
        print(f"Using pre-computed scene groups from dataset (Total scenes: {len(dataset.scene_infos)})")
        
        for s_idx, indices in enumerate(dataset.scene_infos):
            # 过滤：只处理在 args.s_p 和 args.e_p 范围内的帧
            valid_indices = [i for i in indices if args.s_p <= i < args.e_p]
            
            if len(valid_indices) > 0:
                # 由于拿不到真实的 scene_token GUID，我们生成一个替代 ID
                # 格式: scene_0000, scene_0001 ...
                # 这只影响 global 模式的文件名，local 模式依然使用 frame token 命名，不受影响。
                
                # 尝试从第一帧获取 token (如果有的话)，否则生成 ID
                first_info = dataset.nusc_infos[valid_indices[0]]
                s_token = first_info.get('scene_token', f'scene_{s_idx:04d}')
                
                scene_groups[s_token] = valid_indices
    else:
        # 回退逻辑 (如果 Dataset 实现改变了)
        print("[Warning] dataset.scene_infos not found. Falling back to linear search (may fail).")
        for i in range(len(dataset.nusc_infos)):
            if i < args.s_p or i >= args.e_p: continue
            info = dataset.nusc_infos[i]
            s_token = info.get('scene_token', 'unknown_scene') 
            if s_token not in scene_groups: scene_groups[s_token] = []
            scene_groups[s_token].append(i)

    print(f"Valid scenes to process: {len(scene_groups)}")

    # --- 4. 遍历每个场景进行处理 ---
    for s_token, indices in tqdm(scene_groups.items(), desc="Processing Scenes"):
        if s_token == 'unknown_scene': continue
        
        # 确保该场景内的帧是按时间顺序排列的
        indices.sort()
        
        # ================= 分支 A: Global Mode =================
        if args.mode == "global":
            try:
                global_map, patch_box = generator.get_global_scene_map(indices)
                save_path = os.path.join(args.save_root, f"{s_token}_global.npz")
                np.savez_compressed(save_path, bev_map=global_map.astype(np.bool), patch_box=patch_box)
            except Exception as e:
                print(f"[Error] Global map failed for {s_token}: {e}")

        # ================= 分支 B: Local / NTGM Mode =================
        else:
            # 1. 准备数据
            per_cam_poses, gt_boxes_seq = prepare_input_for_scene(dataset, indices)
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            
            # 准备 Ego Poses (Ego -> Global)
            ego_poses_list = []
            for idx in indices:
                info = dataset.nusc_infos[idx]
                trans = info['ego2global_translation']
                rot = Quaternion(info['ego2global_rotation']).rotation_matrix
                m = np.eye(4)
                m[:3, :3] = rot
                m[:3, 3] = trans
                ego_poses_list.append(torch.from_numpy(m).float())
            original_ego2global_tensor = torch.stack(ego_poses_list).to(device)
            
            for k in per_cam_poses:
                per_cam_poses[k] = per_cam_poses[k].to(device)

            # 2. 生成新轨迹
            try:
                first_info = dataset.nusc_infos[indices[0]]
                meta_info = {'dataroot': args.nusc_dataroot, 'location': first_info['location']}
                
                novel_poses_dict = get_interp_novel_trajectories(
                    dataset_type="nuscenes", scene_idx=s_token,
                    original_cam2global_poses=per_cam_poses,
                    original_ego2global_poses=original_ego2global_tensor,
                    traj_type=args.traj_type, target_frames=len(indices),
                    nusc_meta=meta_info, gt_boxes_seq=gt_boxes_seq 
                )
                
                if -1 in novel_poses_dict:
                    new_ego_poses = novel_poses_dict[-1].cpu().numpy()
                else:
                    new_ego_poses = novel_poses_dict[0].cpu().numpy()

            except Exception as e:
                print(f"[Error] Trajectory failed for {s_token}: {e}")
                continue
            
            num_frames = len(indices)
            # 3. 逐帧绘图并保存
            for i, idx in enumerate(tqdm(indices, desc=f"Frames ({s_token})", leave=False)):
                token = dataset.nusc_infos[idx]['token']
                
                # --- 准备坐标变换 ---
                info = dataset.nusc_infos[idx]
                
                # 1. 原始 LiDAR -> Ego
                l2e_r = Quaternion(info['lidar2ego_rotation']).rotation_matrix
                l2e_t = info['lidar2ego_translation']
                lidar2ego = np.eye(4)
                lidar2ego[:3, :3] = l2e_r
                lidar2ego[:3, 3] = l2e_t
                
                # 2. 新的 Ego -> Global (Curr)
                new_ego_pose = new_ego_poses[i]
                
                # 3. Global -> New LiDAR(Curr)
                new_lidar2global = new_ego_pose @ lidar2ego
                new_global2lidar = np.linalg.inv(new_lidar2global) # 用于物体投影
                
                # --- B. 计算 Pose Meta ---
                if i < num_frames - 1:
                    # 获取下一帧索引
                    next_idx = indices[i+1]
                    next_info = dataset.nusc_infos[next_idx]
                    
                    # 1. 下一帧 LiDAR -> Ego (逐帧外参)
                    next_l2e_r = Quaternion(next_info['lidar2ego_rotation']).rotation_matrix
                    next_l2e_t = next_info['lidar2ego_translation']
                    next_lidar2ego = np.eye(4)
                    next_lidar2ego[:3, :3] = next_l2e_r
                    next_lidar2ego[:3, 3] = next_l2e_t
                    
                    # 2. 下一帧 新 Ego Pose
                    next_new_ego_pose = new_ego_poses[i+1]
                    
                    # 3. 下一帧 新 LiDAR Pose
                    next_lidar2global = next_new_ego_pose @ next_lidar2ego
                    
                    # 4. 计算相对变换: inv(Next) @ Curr
                    # 转 Tensor 计算更方便 (或者保持 numpy)
                    m_curr = torch.from_numpy(new_lidar2global).float()
                    m_next = torch.from_numpy(next_lidar2global).float()
                    
                    pose_rel = torch.linalg.inv(m_next) @ m_curr
                    
                    # 提取 12 维向量
                    trans = pose_rel[:3, 3]
                    rot = pose_rel[:3, :3].flatten()
                    current_pose_meta = torch.cat([trans, rot]).numpy()
                else:
                    current_pose_meta = np.array([0,0,0, 1,0,0, 0,1,0, 0,0,1], dtype=np.float32)

                # --- 准备数据过滤 Mask ---
                if "valid_flag" in info:
                    valid_mask = info["valid_flag"]
                else:
                    valid_mask = info["num_lidar_pts"] > 0
                
                # --- 转换物体 ---
                frame_boxes_global = gt_boxes_seq[i]
                
                locs, dims, rots, vels, labels = [], [], [], [], []
                
                for k, box in enumerate(frame_boxes_global):
                    if not valid_mask[k]: continue

                    # 转换中心点
                    g_center = np.ones(4)
                    g_center[:3] = box.center
                    l_center = (new_global2lidar @ g_center)[:3]
                    
                    # 转换旋转角 & 速度
                    rot_mat_g2l = new_global2lidar[:3, :3]
                    new_rot_mat = rot_mat_g2l @ box.orientation.rotation_matrix
                    v_head = new_rot_mat @ np.array([1, 0, 0])
                    new_yaw = np.arctan2(v_head[1], v_head[0])
                    final_yaw = -new_yaw - np.pi / 2  # 修正镜像
                    
                    g_vel = np.array([box.velocity[0], box.velocity[1], 0.0])
                    l_vel = (rot_mat_g2l @ g_vel)[:2]

                    locs.append(l_center)
                    dims.append([box.wlh[0], box.wlh[1], box.wlh[2]]) 
                    rots.append(final_yaw)
                    vels.append(l_vel)
                    
                    if box.name in generator.object_classes:
                        labels.append(generator.object_classes.index(box.name))
                    else:
                        labels.append(-1)
                
                # 构建 Data 字典
                data_dict = None
                if len(locs) > 0:
                    locs = np.array(locs)
                    dims = np.array(dims)
                    rots = np.array(rots).reshape(-1, 1)
                    vels = np.array(vels)
                    labels = np.array(labels)
                    
                    gt_bboxes_np = np.concatenate([locs, dims, rots, vels], axis=1)
                    
                    gt_bboxes_3d = LiDARInstance3DBoxes(
                        gt_bboxes_np, box_dim=9, origin=(0.5, 0.5, 0.5)
                    ).convert_to(Box3DMode.LIDAR)
                    
                    data_dict = {
                        "gt_bboxes_3d": gt_bboxes_3d,
                        "gt_labels_3d": labels
                    }

                # --- 生成地图 (带超时保护) ---
                # 如果没有加 signal，直接用 bev_map = generator.get_map_info(...) 即可
                try:
                    bev_map = generator.get_map_info(data_dict, idx, override_ego_pose=new_ego_poses[i])
                except Exception as e:
                    # print(f"\n[Err] Map gen failed at {token}: {e}") # 可选：减少刷屏
                    num_ch = 18 
                    bev_map = np.zeros((num_ch, 200, 200), dtype=bool)

                # 保存
                save_path = os.path.join(args.save_root, f"{token}.npz")
                np.savez_compressed(
                    save_path, 
                    bev_map=bev_map.astype(bool),
                    pose_meta=current_pose_meta
                )

if __name__ == "__main__":
    main()


"""
# 1. 设置 Python 路径，确保能找到 occupancy_gen 模块
export PYTHONPATH=$PYTHONPATH:$(pwd)
export PYTHONPATH=$PYTHONPATH:$(pwd)/occupancy_gen
# 2. 运行生成脚本
python occupancy_gen/12hz_processing/gen_novel_bevlayout.py \
  --imageset ./data/nuscenes_mmdet3d-12Hz/nuscenes_mini_advanced_12Hz_infos_val.pkl \
  --nusc_dataroot ./data/nuscenes \
  --save_root ./data/bev_layout/12hz_mini_left_lane_change/val \
  --mode local \
  --traj_type change_lane_left

python occupancy_gen/12hz_processing/gen_novel_bevlayout.py \
  --imageset ./data/nuscenes_mmdet3d-12Hz/nuscenes_mini_advanced_12Hz_infos_val.pkl \
  --nusc_dataroot ./data/nuscenes \
  --save_root ./data/bev_layout/12hz_mini_right_lane_change/val \
  --mode local \
  --traj_type change_lane_right

python occupancy_gen/12hz_processing/gen_novel_bevlayout.py \
  --imageset ./data/nuscenes_mmdet3d-12Hz/nuscenes_mini_advanced_12Hz_infos_val.pkl \
  --nusc_dataroot ./data/nuscenes \
  --save_root ./data/bev_layout/12hz_mini_acc/val \
  --mode local \
  --traj_type acc
"""