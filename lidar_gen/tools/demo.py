"""
demo.py
---------
演示脚本：基于 Occupancy（体素占据）生成点云的最小化 Demo。

功能：
- 从占据体文件加载稀疏体素数据（示例文件 `asserts/occ_demo.npy`）
- 将体素索引转换为模型需要的特征（绝对坐标、球坐标、one-hot 类别）
- 使用已训练好的 Occ2LiDAR 模型前向推理，输出点云 `asserts/pc_demo.ply`

适用场景：当你想快速验证某个 checkpoint 能否把 Occupancy 生成合理点云时使用。

注意事项：
- 该脚本为演示用途，处理单样本，不做批量优化。
- 输入的占据体文件应为稀疏表示（非零体素位置可由 `np.nonzero()` 提取）。
"""

import argparse
import logging
from collections import defaultdict
from pathlib import Path

import numpy as np
import open3d as o3d
import torch
from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets import DatasetTemplate
from pcdet.datasets.nuscenes_occ.occ_lidar_gen import cartesian_to_spherical, load_occ_gt
from pcdet.models import build_network, load_data_to_gpu

CFG = "tools/cfgs/nuscenes_occ_models/occ2lidar_sparseunet_renderv2_s_priorsampler_p54_r200_intenw10_raydropw02_prerays.yaml"
CKPT = "checkpoints/occ2lidar.pth"
OCC_SIZE = [200, 200, 16]
POINT_CLOUD_RANGE = [-50.0, -50.0, -5.0, 50.0, 50.0, 3.0]
VOXEL_SIZE = [0.5, 0.5, 0.5]
CLASS_NAMES = [
    "noise",
    "barrier",
    "bicycle",
    "bus",
    "car",
    "construction",
    "motorcycle",
    "pedestrian",
    "trafficcone",
    "trailer",
    "truck",
    "driveable_surface",
    "other",
    "sidewalk",
    "terrain",
    "mannade",
    "vegetation",
]
N_CLASSES = len(CLASS_NAMES)
OCC_FILE = "asserts/occ_demo.npy"


def prepare_occ(occ_file):
    """
    读取占据体文件并构建模型输入的 data_dict。

    处理步骤：
    1. 使用 `load_occ_gt` 读取占据体稀疏矩阵（值 0..N 或 255 表示无标签）
    2. 将稀疏索引转为 (x,y,z,cls) 格式并过滤越界坐标
    3. 将体素索引转换为绝对坐标 (米)，计算球坐标特征 (theta,phi,r)
    4. 对类标签做 one-hot 编码，拼接为最终的 `occ_feature`
    5. 生成布尔体素网格 `grid`（用于 voxelization / VFE）

    返回：标准化的 `data_dict`，包含 key: 'occ', 'grid', 'frame_id'
    """

    with open(occ_file, "rb") as f:
        # load_occ_gt 将文件读取并返回形如 (Z,Y,X) 的稀疏矩阵
        occ = load_occ_gt(f, grid_size=np.array(OCC_SIZE))
        # 255 通常用于无效标签，占位为 0（background）
        occ[occ == 255] = 0

    # nonzero 返回 (z,y,x) 索引，统一成 (x,y,z) 以便后续处理
    occ_loc = np.stack(occ.nonzero(), axis=-1)[:, [2, 1, 0]]
    occ = np.concatenate(
        [occ_loc, occ[occ_loc[:, 2], occ_loc[:, 1], occ_loc[:, 0]][:, None]], axis=-1
    )

    # 重排为 (z,y,x,cls) -> (x,y,z,cls)
    occ = occ[:, [2, 1, 0, 3]]

    data_dict = dict()
    data_dict["occ"] = occ

    # 过滤出位于网格范围内的体素
    occ_range_mask = (
        (data_dict["occ"][:, 0] >= 0)
        & (data_dict["occ"][:, 0] < OCC_SIZE[0])
        & (data_dict["occ"][:, 1] >= 0)
        & (data_dict["occ"][:, 1] < OCC_SIZE[1])
        & (data_dict["occ"][:, 2] >= 0)
        & (data_dict["occ"][:, 2] < OCC_SIZE[2])
    )
    data_dict["occ"] = data_dict["occ"][occ_range_mask]
    data_dict["occ"] = data_dict["occ"][:, [2, 1, 0, 3]]

    # 将体素索引转换到真实世界坐标系（米）以计算角度/深度特征
    voxel_size = np.array(VOXEL_SIZE).reshape((-1, 3))
    pc_range = np.array(POINT_CLOUD_RANGE[:3]).reshape((-1, 3))
    xyz = data_dict["occ"][:, [2, 1, 0]]
    occ_labels = data_dict["occ"][:, -1]
    xyz = (xyz + 0.5) * voxel_size + pc_range

    # 计算球坐标 (theta, phi, r)
    tpr = cartesian_to_spherical(xyz)
    # 类别 one-hot 编码
    cls_encoded = np.eye(N_CLASSES)[occ_labels]
    occ_feature = np.concatenate([xyz, tpr, cls_encoded], axis=-1)
    data_dict["occ"] = np.concatenate([data_dict["occ"], occ_feature], axis=-1)

    # 构建布尔体素网格（用于后续 VFE / voxelization）
    xyz = data_dict["occ"][:, [2, 1, 0]].astype(np.int32)
    data_dict["grid"] = np.zeros(OCC_SIZE, dtype=bool)
    data_dict["grid"][xyz[:, 0], xyz[:, 1], xyz[:, 2]] = True
    data_dict["grid"] = torch.from_numpy(data_dict["grid"])

    data_dict["frame_id"] = "demo"
    return data_dict


class DemoDataset(DatasetTemplate):
    def __init__(self, dataset_cfg, class_names, occ_file, training=True, root_path=None, logger=None):
        """
        演示用数据集包装器：

        - 只包含单个样本（length == 1），用于快速将占据体转为模型输入
        - `occ_file`: 指向占据体文件路径（.npy/.npz）
        """
        super().__init__(
            dataset_cfg=dataset_cfg, class_names=class_names, training=training, root_path=root_path, logger=logger
        )
        self.occ_file = occ_file

    def __len__(self):
        return 1

    def __getitem__(self, idx):
        # 委托给 prepare_occ 构建 data_dict
        return prepare_occ(self.occ_file)

    @staticmethod
    def collate_batch(batch_list):
        data_dict = defaultdict(list)
        for cur_sample in batch_list:
            for key, val in cur_sample.items():
                data_dict[key].append(val)
        ret = {}
        ret["batch_size"] = len(batch_list)
        for key, val in data_dict.items():
            if key in ["points", "occ", "did_return"]:
                coors = []
                if isinstance(val[0], list):
                    val = [i for item in val for i in item]
                for i, coor in enumerate(val):
                    if key == "did_return":
                        coor = coor[:, np.newaxis].astype(np.int32)
                    coor_pad = np.pad(coor, ((0, 0), (1, 0)), mode="constant", constant_values=i)
                    coors.append(coor_pad)
                ret[key] = np.concatenate(coors, axis=0)
            elif key in ["points_in_occ", "grid"]:
                ret[key] = val
            elif key in ["frame_id", "end_flag", "tra"]:
                ret[key] = val
        return ret


def parse_config():
    """
    解析命令行参数并加载配置文件。

    命令行参数：
    - --cfg_file: 指定模型配置文件（YAML）
    - --ckpt: 指定模型 checkpoint
    - --occ_file: 指定占据体输入文件
    """
    parser = argparse.ArgumentParser(description="arg parser")
    parser.add_argument("-c", "--cfg_file", type=str, default=CFG, help="specify the config for training")
    parser.add_argument("--ckpt", type=str, default=CKPT, help="checkpoint to start from")
    parser.add_argument("--occ_file", type=str, default=OCC_FILE, help="occ file to start from")
    args = parser.parse_args()

    cfg_from_yaml_file(args.cfg_file, cfg)
    cfg.TAG = Path(args.cfg_file).stem
    cfg.EXP_GROUP_PATH = "/".join(args.cfg_file.split("/")[1:-1])  # remove 'cfgs' and 'xxxx.yaml'

    # 固定随机种子确保 demo 的可重复性
    np.random.seed(1024)

    return args, cfg


def main():
    """
    运行 demo：
    1. 创建 DemoDataset 并构建模型
    2. 将单样本数据转为 batch 并上 GPU
    3. 执行前向推理，提取预测点云并保存为 PLY
    """

    args, cfg = parse_config()

    # 构建演示数据集（单样本）
    test_set = DemoDataset(
        dataset_cfg=cfg.DATA_CONFIG,
        class_names=cfg.CLASS_NAMES,
        occ_file=args.occ_file,
        training=False,
        logger=None,
    )

    # 构建模型并加载 checkpoint
    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=test_set)
    model.load_params_from_file(filename=args.ckpt, logger=logging.getLogger())
    model.cuda()

    # 准备单样本 batch 并上传 GPU
    batch_dict = test_set[0]
    batch_dict = test_set.collate_batch([batch_dict])
    load_data_to_gpu(batch_dict)

    # 推理并保存点云
    model.eval()
    with torch.no_grad():
        pred_dicts, _ = model(batch_dict)
        # 模型输出的关键字段为 'pc_out'，取第 0 个样本并取前三列 (x,y,z)
        pred_dicts = pred_dicts["pc_out"][0][:, :3].cpu().numpy()
        pc = o3d.geometry.PointCloud()
        pc.points = o3d.utility.Vector3dVector(pred_dicts)
        o3d.io.write_point_cloud("asserts/pc_demo.ply", pc)


if __name__ == "__main__":
    main()
