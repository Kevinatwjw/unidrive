"""
infer.py
-------------
此脚本用于基于占据体（Occupancy）生成点云的演示/推理流程。

主要功能：
- 定义一个轻量的 `DemoDataset`（继承自 `Occ2LiDARDataset`），用于加载占据体（.npz/.npy）数据并转换为模型输入。
- 构建模型并加载 checkpoint，逐样本执行推理（forward），得到点云相关输出。

数据格式约定：
- `occ_root` 下为以样本 token 命名的文件，例如 `<token>.npz`。
- 单个 `.npz` 文件内部为稀疏体素矩阵（非稠密张量），脚本通过 `np.nonzero()` 读取非空体素索引与类别。 

使用示例：
    python tools/infer.py --cfg_file <cfg.yaml> --ckpt <model.pth> --data_path <demo_root>

注意：该脚本为演示用（单样本逐条处理），不做批量并行优化。
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets import DatasetTemplate, Occ2LiDARDataset
from pcdet.models import build_network, load_data_to_gpu
from pcdet.utils import common_utils


def cartesian_to_spherical(coords):
    """
    将笛卡尔坐标 (x,y,z) 转为球坐标表示 (theta, phi, r)，并返回形状为 (N,3) 的数组。

    说明：
    - theta: 在 XY 平面上的极角 (arctan2(y,x))，范围 (-pi, pi]
    - phi: 与 Z 轴的夹角（注意：此处使用 arctan2(sqrt(x^2+y^2), z) 的形式）
    - r: 到原点的欧氏距离

    这个转换用于为每个占据体点计算角度/深度特征，便于后续的渲染或特征编码。
    """

    x = coords[:, 0]
    y = coords[:, 1]
    z = coords[:, 2]

    r = np.sqrt(x ** 2 + y ** 2 + z ** 2)
    theta = np.arctan2(y, x)
    phi = np.arctan2(np.sqrt(x ** 2 + y ** 2), z)

    return np.stack((theta, phi, r), axis=-1)


class DemoDataset(Occ2LiDARDataset):
    """
    演示用数据集（继承自 Occ2LiDARDataset）

    主要职责：
    - 从 `dataset_cfg.all_files` 指定的 JSON 映射表中读取样本列表
    - 按索引加载对应的 `<token>.npz` 占据体文件
    - 将稀疏体素（非零坐标 + 类别）转换为模型需要的特征：
        [x, y, z, theta, phi, r, one-hot-class]
    - 生成一个 `grid` 布尔体素掩码并放入 `data_dict`（供后续 VFE/voxelization 使用）

    注意：演示模式下会在缺失文件时随机重采样样本以保证流程不中断。
    """

    def __init__(self, dataset_cfg, class_names, training=True, root_path=None, logger=None):
        DatasetTemplate.__init__(
            self,
            dataset_cfg=dataset_cfg,
            class_names=class_names,
            training=training,
            root_path=root_path,
            logger=logger,
        )
        # 从配置中读取占据体根目录与样本映射文件路径
        occ_root = dataset_cfg.occ_root
        all_files = dataset_cfg.all_files
        self.class_names = class_names
        self.point_cloud_range = dataset_cfg.POINT_CLOUD_RANGE
        self.occ_size = dataset_cfg.GRID_SIZE
        self.occ_root = occ_root

        # all_files 是一个 JSON 文件（dict），key: idx(str) -> value: <token>.npz
        with open(all_files, "r") as split_json:
            self.full_list = json.load(split_json)

        self.length = len(self.full_list)

        # 预计算尺度因子，用于将体素索引和 xyz 互相转换
        self.scale_xyz = self.occ_size[0] * self.occ_size[1] * self.occ_size[2]
        self.scale_yz = self.occ_size[1] * self.occ_size[2]
        self.scale_z = self.occ_size[2]

    def __getitem__(self, idx):
        """
        返回单样本的 data_dict，包含键：'occ'（稀疏特征列表）和 'grid'（体素布尔掩码）。

        处理步骤概览：
        1. 根据索引找到映射的占据体文件名 -> 构造文件路径
        2. 使用 `np.load` 读取占据体（稀疏表示）并提取非零位置与类别
        3. 将体素索引转换为绝对坐标（用于 data augmentor）
        4. 调用 `prepare_data`（继承自父类）做标准的数据预处理
        5. 计算角度/距离特征并进行 one-hot 类别编码，最终拼接为 occ_feature
        6. 构建布尔体素网格 `grid` 并返回
        """

        input_dict = {}
        occ_filename = self.full_list[str(idx)]
        input_dict["frame_id"] = "-".join(occ_filename.split("/"))
        # 期望占据体文件存储为 <occ_root>/<token>.npz
        occ_filepath = self.occ_root + "/" + occ_filename.split("/")[0] + ".npz"
        if not os.path.exists(occ_filepath):
            # 若文件丢失，随机返回另一个样本，避免演示流程中断
            return self.__getitem__(np.random.randint(0, len(self)))

        occ = np.load(occ_filepath)
        # occ 非零索引 (z,y,x) -> 转为 (x,y,z) 顺序用于后续处理
        occ_loc = np.stack(occ.nonzero(), axis=-1)[:, [2, 1, 0]]
        # 将位置和类别值拼接成 [x, y, z, cls]
        occ = np.concatenate([occ_loc, occ[occ_loc[:, 2], occ_loc[:, 1], occ_loc[:, 0]][:, None]], axis=-1)

        # 转为绝对坐标（米），以便数据增强模块使用
        input_dict["occ"] = occ[:, [2, 1, 0, 3]].astype("float32")
        voxel_size = np.array(self.voxel_size).reshape((-1, 3))
        pc_range = np.array(self.point_cloud_range[:3]).reshape((-1, 3))
        input_dict["occ"][:, :3] = (input_dict["occ"][:, :3] + 0.5) * voxel_size + pc_range

        # 交由父类的数据预处理（如坐标变换、随机增强等）
        data_dict = self.prepare_data(data_dict=input_dict)

        # prepare_data 返回后，data_dict['occ'] 仍为 (N, [z,y,x,cls]) 形式
        # 将其转换回体素坐标系（ZYX -> 实数坐标）以计算角度/深度特征
        data_dict["occ"][:, :3] = (data_dict["occ"][:, :3] - pc_range) / voxel_size
        data_dict["occ"] = data_dict["occ"].astype(occ.dtype)

        # 过滤出在网格范围内的体素
        occ_range_mask = (
            (data_dict["occ"][:, 0] >= 0)
            & (data_dict["occ"][:, 0] < self.grid_size[0])
            & (data_dict["occ"][:, 1] >= 0)
            & (data_dict["occ"][:, 1] < self.grid_size[1])
            & (data_dict["occ"][:, 2] >= 0)
            & (data_dict["occ"][:, 2] < self.grid_size[2])
        )
        data_dict["occ"] = data_dict["occ"][occ_range_mask]
        data_dict["occ"] = data_dict["occ"][:, [2, 1, 0, 3]]

        # 计算额外特征：绝对坐标 (xyz) + 球坐标 (theta,phi,r) + one-hot 类别
        xyz = data_dict["occ"][:, [2, 1, 0]]
        occ_labels = data_dict["occ"][:, -1]
        xyz = (xyz + 0.5) * voxel_size + pc_range
        tpr = cartesian_to_spherical(xyz)
        cls_encoded = np.eye(len(self.class_names))[occ_labels]
        occ_feature = np.concatenate([xyz, tpr, cls_encoded], axis=-1)
        data_dict["occ"] = np.concatenate([data_dict["occ"], occ_feature], axis=-1)

        # 构建体素布尔网格（用于后续 VFE / voxelization）
        xyz = data_dict["occ"][:, [2, 1, 0]].astype(np.int32)
        data_dict["grid"] = np.zeros(self.occ_size, dtype=bool)
        data_dict["grid"][xyz[:, 0], xyz[:, 1], xyz[:, 2]] = True
        data_dict["grid"] = torch.from_numpy(data_dict["grid"])

        return data_dict


CFG = "tools/cfgs/nuscenes_occ_models/occ2lidar_sparseunet_renderv2_s_nopriorsampler_p36_r200_intenw10_raydropw02.yaml"
CKPT = "exps/occ2lidar_sparseunet_renderv2_s_priorsampler_p54_r200_intenw10_raydropw02/ckpt/checkpoint_epoch_20.pth"


def parse_config():
    parser = argparse.ArgumentParser(description="arg parser")
    parser.add_argument("--cfg_file", type=str, default=CFG, help="specify the config for demo")
    parser.add_argument(
        "--data_path", type=str, default="demo_data", help="specify the point cloud data file or directory"
    )
    parser.add_argument("--ckpt", type=str, default=CKPT, help="specify the pretrained model")

    args = parser.parse_args()

    cfg_from_yaml_file(args.cfg_file, cfg)

    return args, cfg


def main():
    args, cfg = parse_config()
    logger = common_utils.create_logger()
    demo_dataset = DemoDataset(
        dataset_cfg=cfg.DATA_CONFIG,
        class_names=cfg.CLASS_NAMES,
        training=False,
        root_path=Path(args.data_path),
        logger=logger,
    )
    logger.info(f"Total number of samples: \t{len(demo_dataset)}")

    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=demo_dataset)
    model.load_params_from_file(filename=args.ckpt, logger=logger, to_cpu=True)
    model.cuda()
    model.eval()
    with torch.no_grad():
        for idx, data_dict in enumerate(demo_dataset):
            data_dict = demo_dataset.collate_batch([data_dict])
            load_data_to_gpu(data_dict)
            pred_dicts, _ = model.forward(data_dict)


if __name__ == "__main__":
    main()
