"""将 Occ 语义渲染结果二值化为有效投影 mask 并落盘。

输出结构：
    <render_path>/CAM_XXX/<base_name>.npz   (key: mask, uint8, 0/1)

可选可视化：当 `--vis_name` 命中 `base_name` 时，会同时保存：
    <render_path>/vis/CAM_XXX/<base_name>.png  (0/255)
python GS_Scene/tools/render_eval_condition_gt.py \
  --occ_path "data/gts" \
  --render_path "data/occ_visible_mask"

python GS_Scene/tools/render_eval_condition_gt.py \
  --occ_path "data/gts" \
  --render_path "data/occ_visible_mask" \
  --vis_name "n008-2018-05-21-11-06-59-0400__CAM_BACK__1526915243537570" \
  --only_vis \
  --overwrite
"""
import os
import pickle
import logging
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
from tqdm import tqdm

from video_gen.gs_render.gaussian_model.gaussian_renderer import render_semantic_depth
from pyquaternion import Quaternion

## 200 occ3d: 该脚本处理的是 Occ3D-nuScenes 数据集格式 (200x200x16 分辨率)
cams = ["CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_RIGHT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_FRONT_LEFT"]


def _iter_frames_from_pkl(pkl_path: str):
    """兼容 scene->frames 字典格式的 temporal pkl 遍历器。"""
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)
    infos = data["infos"]
    if not isinstance(infos, dict):
        raise ValueError(f"Expected pkl['infos'] dict, got {type(infos)}")
    for scene_name, frames in infos.items():
        if not isinstance(frames, list):
            raise ValueError("Expected infos[scene] to be a list of frame dicts.")
        for frame in frames:
            if "scene_name" not in frame:
                frame = dict(frame)
                frame["scene_name"] = str(scene_name)
            yield frame


def _base_name_from_cam_info(cam_info: dict) -> str:
    data_path = cam_info.get("data_path")
    if not data_path:
        raise KeyError("cam_info missing 'data_path'")
    return Path(str(data_path)).stem


def _save_mask_npz(path: str, mask: np.ndarray) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, mask=mask.astype(np.uint8))
    os.replace(tmp, path)


def replace_occ_grid_with_bev(
    input_occ, bevlayout, driva_area_idx=11, bev_replace_idx=[1, 5, 6], occ_replace_new_idx=[17, 18, 19]
):
    raise RuntimeError("BEV layout fusion was removed from this script.")


def load_occ_layout(layout_path):
    raise RuntimeError("BEV layout fusion was removed from this script.")


def render_occ_semantic_map(
    item_data,
    base_path,
    occ_base_path,
    vis_name: str = "",
    logger=None,
):
    """
    【核心渲染管线】：加载数据 -> 数据融合 -> 3DGS 渲染 -> 保存结果
     dict_keys(['lidar_path', 'token', 'prev', 'next', 'can_bus', 'frame_idx', 'sweeps', 'cams', 'scene_token',
                'lidar2ego_translation', 'lidar2ego_rotation', 'ego2global_translation', 'ego2global_rotation',
                'timestamp', 'occ_gt_path', 'gt_boxes', 'gt_names', 'gt_velocity', 'num_lidar_pts', 'num_radar_pts',
                'valid_flag'])

    """

    sample_token = item_data["token"]

    if logger:
        logger.info(f"{'='*20} Processing Token: {sample_token} {'='*20}")

    # 1. 加载 3D GT Occupancy
    # 注意：GT 数据通常直接存储在 .npz 的 'occ' 键中，已经是体素网格
    # TODO:和从Occ3D中下载的GT数据格式不太一样，使用需要更改
    occ_label = load_occ_gt(
        occ_root=Path(occ_base_path),
        token=sample_token,
        scene_name=item_data.get("scene_name"),
    )
    occ_label[occ_label == 17] = 0  # 17 -> 0

    semantics = occ_label

    image_shape = (900, 1600) # 目标渲染分辨率（与原图全尺寸对齐）

    # 3. 构建 3D 几何结构 (Geometry Construction)
    # 将体素网格转换为点云（高斯球中心）
    semantics = torch.from_numpy(semantics.astype(np.float32))  # 200, 200, 16
    # 生成体素中心的世界坐标
    # 范围 x:[-40, 40], y:[-40, 40], z:[-1, 5.4] 是 Occ3D-nuScenes 的标准范围
    xyz = (
        create_full_center_coords(shape=(200, 200, 16), x_range=(-40.0, 40.0), y_range=(-40.0, 40.0), z_range=(-1, 5.4))
        .view(-1, 3)
        .cuda()
        .float()
    )

    # load semantic data ------------------------------------------------------------------------------
    # 4. 准备 3DGS 属性 (Attributes Preparation)
    # 展平语义标签，用于筛选非空体素
    semantics_gt = semantics.view(-1, 1)  # (200, 200, 16) -> (640000, 16)
    # 掩码：只保留非空体素
    occ_mask = semantics_gt[:, 0] != 0
    semantics_gt = semantics_gt.permute(1, 0)
    # Opacity (不透明度): 非空体素设为 1 (完全不透明)
    opacity = (semantics_gt.clone() != 0).float()
    opacity = opacity.permute(1, 0).cuda()

    # Semantics (语义特征): One-hot Encoding
    # 将整数标签转换为 20 维的 One-hot 向量，用于光栅化插值
    semantics = torch.zeros((20, semantics_gt.shape[1])).cuda().float()
    color = torch.zeros((3, semantics_gt.shape[1])).cuda()
    for i in range(20):
        semantics[i] = semantics_gt == i

    # Gaussian 属性赋值
    rgb = color.permute(1, 0).float()                   # RGB 颜色 (此处全黑，实际渲染用 feat)
    feat = semantics.permute(1, 0).float()              # 语义特征 (用于渲染语义图)
    rot = torch.zeros((xyz.shape[0], 4)).cuda().float() # 旋转: 单位四元数 [1, 0, 0, 0]
    rot[:, 0] = 1

    # [关键] 缩放 (Scale)
    # 体素是立方体，高斯是椭球。这里将 scale 设为 0.2。
    # 由于体素间距是 0.4m (80m/200)，0.2 相当于半径，正好填满体素空间，防止重叠过多或空隙。
    scale = torch.ones((xyz.shape[0], 3)).cuda().float() * 0.2

    # 5. 循环渲染 6 个相机视角
    for cam in cams:
        cam_info = item_data["cams"][cam]
        base_name = _base_name_from_cam_info(cam_info)
        # 内参矩阵 (Intrinsics)
        camera_intrinsic = np.eye(3).astype(np.float32)
        intrinsic_key = (
            "camera_intrinsics" if "camera_intrinsics" in cam_info else "cam_intrinsic"
        )
        camera_intrinsic[:3, :3] = cam_info[intrinsic_key]
        camera_intrinsic = torch.from_numpy(camera_intrinsic).cuda().float()
        # 外参矩阵 (Extrinsics)
        # 这里的矩阵代表 Sensor (Camera) -> Ego 的变换
        c2e = Quaternion(cam_info["sensor2ego_rotation"]).transformation_matrix
        c2e[:3, 3] = np.array(cam_info["sensor2ego_translation"])
        c2e = torch.from_numpy(c2e).cuda().float()

        camera_extrinsic = c2e
        # [核心调用] 3DGS 渲染
        # render 函数内部会将 3D 高斯投影到 2D 图像平面
        # 这里的 xyz 坐标是在 Ego 坐标系下的（create_full_center_coords 生成的就是以 Ego 为中心的 Grid）
        # 而 camera_extrinsic 也是相对于 Ego 的，所以坐标系是匹配的。
        render_pkg = render_semantic_depth(
            camera_extrinsic,
            camera_intrinsic,
            image_shape,
            xyz[occ_mask],
            rgb[occ_mask],
            feat[occ_mask],
            rot[occ_mask],
            scale[occ_mask],
            opacity[occ_mask],
            bg_color=[0, 0, 0],
        )

        render_semantic = render_pkg["render_feat"]

        valid_mask = (
            torch.max(render_semantic, dim=0)[1].squeeze().cpu().numpy() > 0
        ).astype(np.uint8)
        out_path = os.path.join(base_path, cam, f"{base_name}.npz")
        _save_mask_npz(out_path, valid_mask)

        if vis_name and vis_name in base_name:
            vis_path = os.path.join(base_path, "vis", cam, f"{base_name}.png")
            os.makedirs(os.path.dirname(vis_path), exist_ok=True)
            cv2.imwrite(vis_path, valid_mask * 255)

    if logger:
        logger.info("Saved occ masks under: %s", base_path)


def load_occ_gt(
    *,
    occ_root: Path,
    token: str,
    scene_name: Optional[str] = None,
) -> np.ndarray:
    """加载 GT Occupancy 数据（自动适配多种目录结构）。

    兼容常见布局：
    1) <occ_root>/<scene_name>/<token>/labels.npz
    2) <occ_root>/<token>/labels.npz
    3) <occ_root>/<token>.npz
    """
    candidates: list[Path] = []
    if scene_name:
        candidates.append(occ_root / str(scene_name) / token / "labels.npz")
    candidates.append(occ_root / token / "labels.npz")
    candidates.append(occ_root / f"{token}.npz")

    occ_path: Path | None = None
    for p in candidates:
        if p.exists():
            occ_path = p
            break
    if occ_path is None:
        raise FileNotFoundError(
            "Occ file not found. Tried: " + ", ".join(str(p) for p in candidates)
        )

    with np.load(
        str(occ_path),
        allow_pickle=True,
        encoding="bytes",
    ) as layout:
        for key in ("occ", "semantics", "arr_0"):
            if key in layout:
                return np.asarray(layout[key])
        keys = list(layout.keys())
        if not keys:
            raise KeyError(f"Empty occ npz: {occ_path}")
        return np.asarray(layout[keys[0]])


def create_full_center_coords(shape, x_range, y_range, z_range):
    """
    生成规则体素网格的中心坐标。
    输出 tensor 形状为 (W, H, D, 3) -> view 后为 (N, 3)
    """
    x = torch.linspace(x_range[0], x_range[1], shape[0]).view(-1, 1, 1).expand(shape)
    y = torch.linspace(y_range[0], y_range[1], shape[1]).view(1, -1, 1).expand(shape)
    z = torch.linspace(z_range[0], z_range[1], shape[2]).view(1, 1, -1).expand(shape)

    center_coords = torch.stack((x, y, z), dim=-1)

    return center_coords


if __name__ == "__main__":

    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument(
        "--info_pkls",
        nargs="+",
        type=str,
        default=[
            "data/nuscenes_infos_train_temporal_v3_scene.pkl",
            "data/nuscenes_infos_val_temporal_v3_scene.pkl",
        ],
    )
    parser.add_argument("--occ_path", type=str, default="data/gts")
    parser.add_argument("--render_path", type=str, default="data/occ_visible_mask")
    parser.add_argument("--vis_name", type=str, default="")
    parser.add_argument(
        "--only_vis",
        action="store_true",
        help=(
            "If set, only process frames whose base_name matches --vis_name "
            "(substring match). Stops after the first hit."
        ),
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    logger = logging.getLogger("RenderLogger")

    # 记录实验配置头信息
    logger.info("=== Rendering Experiment Started ===")
    logger.info(f"Command Args: {args}")
    logger.info(f"OCC Input Source: {args.occ_path}")
    logger.info(f"Output Render Path: {args.render_path}")
    logger.info("=====================================")
    
    if args.only_vis and not args.vis_name:
        raise ValueError("--only_vis requires --vis_name to be non-empty.")

    found_vis = False
    for pkl_path in args.info_pkls:
        pkl_name = os.path.basename(pkl_path).lower()
        split_name = "train" if "train" in pkl_name else "val"
        occ_base_path = os.path.join(args.occ_path, split_name)
        if not os.path.isdir(occ_base_path):
            occ_base_path = args.occ_path

        logger.info("Loading pkl: %s", pkl_path)
        for item in tqdm(
            _iter_frames_from_pkl(pkl_path),
            desc=os.path.basename(pkl_path),
            unit="frame",
            dynamic_ncols=False,
            mininterval=5.0,
            maxinterval=30.0,
            smoothing=0.0,
        ):
            try:
                base_name = _base_name_from_cam_info(item["cams"][cams[0]])
                if args.only_vis and args.vis_name not in base_name:
                    continue
                out_path = os.path.join(args.render_path, cams[0], f"{base_name}.npz")
                if os.path.exists(out_path) and not args.overwrite:
                    if args.only_vis:
                        found_vis = True
                        break
                    continue
                render_occ_semantic_map(
                    item,
                    args.render_path,
                    occ_base_path=occ_base_path,
                    vis_name=args.vis_name,
                    logger=logger,
                )
                if args.only_vis:
                    found_vis = True
                    break
            except Exception as e:
                err_msg = f"Error processing token {item.get('token', 'unknown')}: {e}"
                tqdm.write(err_msg)
                logger.error(err_msg, exc_info=True)
                with open("./error_list.txt", "a") as f:
                    f.write(str(item.get("token", "unknown")) + "\n")
                continue
        if args.only_vis and found_vis:
            break
    if args.only_vis and not found_vis:
        logger.warning("No frame matched --vis_name=%r in provided PKLs.", args.vis_name)
    logger.info("=== Rendering Experiment Finished ===")