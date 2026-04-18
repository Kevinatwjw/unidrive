"""桥接脚本：将 OCC 生成 + 扩散模型的输出，转写为 DGGT 训练所需的目录结构。

DGGT 的 WaymoOpenDataset 期望如下目录：
    <image_dir>/<scene_id>/
        images/          000_0.jpg, 001_0.jpg, ...
        sky_masks/        000_0.png, 001_0.png, ...
        fine_dynamic_masks/all/  000_0.png, 001_0.png, ... (可选)
        ego_pose/         000.txt, 001.txt, ... (可选，DGGT 自己预测 pose)
        extrinsics/       0.txt (可选)
        intrinsics/       0.txt (可选)

本脚本从以下来源构造上述目录：
    1. 扩散模型输出的 RGB 图像 → images/
    2. OCC 语义投影的 sky_mask → sky_masks/
    3. OCC 语义投影的 dynamic_mask → fine_dynamic_masks/all/
    4. （可选）ego_pose / intrinsics / extrinsics → 直接复制或从 pkl 提取

用法：
    python bridge_diffusion_to_dggt.py \
        --diffusion_image_dir ./data/diffusion_output/images \
        --occ_render_dir ./data/rendered_conditions/val \
        --output_dir ./data/dggt_scenes \
        --pkl_path ./data/nuscenes_infos.pkl \
        --num_cameras 6
"""

import argparse
import logging
import os
import pickle
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
from PIL import Image

logger = logging.getLogger(__name__)

CAM_NAMES = [
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_FRONT_LEFT",
]

NUSCENES_DYNAMIC_SEM_IDS = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10}
NUSCENES_SKY_SEM_ID = None  # NuScenes OCC 无专用 sky 类，用 empty(17→0) 近似


def sky_mask_from_semantic_render(
    semantic_npz_path: str,
    cam_idx: int,
    target_h: int,
    target_w: int,
) -> np.ndarray:
    """从 gs_render 输出的语义图生成 sky mask。

    语义图中 class 0（empty/background）在高处区域大概率对应天空。
    DGGT 约定：sky_mask 中 0 = 天空, 非 0 = 非天空。
    """
    data = np.load(semantic_npz_path, allow_pickle=True)
    sem = data[f"arr_{cam_idx}"]  # (H_render, W_render)

    sky_region = (sem == 0).astype(np.uint8) * 255
    sky_mask_resized = cv2.resize(
        sky_region, (target_w, target_h), interpolation=cv2.INTER_NEAREST,
    )
    inverted = 255 - sky_mask_resized
    return inverted


def dynamic_mask_from_semantic_render(
    semantic_npz_path: str,
    cam_idx: int,
    target_h: int,
    target_w: int,
    dynamic_ids: Optional[set[int]] = None,
) -> np.ndarray:
    """从 gs_render 输出的语义图生成动态物体 mask。

    将属于 DYNAMIC_SEM_IDS 的像素标记为动态 (255)，其余为 0。
    """
    if dynamic_ids is None:
        dynamic_ids = NUSCENES_DYNAMIC_SEM_IDS

    data = np.load(semantic_npz_path, allow_pickle=True)
    sem = data[f"arr_{cam_idx}"]  # (H_render, W_render)

    dyn_region = np.isin(sem, list(dynamic_ids)).astype(np.uint8) * 255
    dyn_resized = cv2.resize(
        dyn_region, (target_w, target_h), interpolation=cv2.INTER_NEAREST,
    )
    return dyn_resized


def build_dggt_scene_from_diffusion(
    scene_id: str,
    diffusion_image_paths: list[str],
    semantic_npz_paths: list[str],
    output_dir: str,
    cam_idx: int = 0,
    target_h: int = 900,
    target_w: int = 1600,
    ego_poses: Optional[list[np.ndarray]] = None,
    intrinsic: Optional[np.ndarray] = None,
    extrinsic: Optional[np.ndarray] = None,
) -> None:
    """将单个场景的扩散输出写成 DGGT 目录。

    Args:
        scene_id: 场景 ID（如 "000"）。
        diffusion_image_paths: T 帧扩散 RGB 图像路径列表。
        semantic_npz_paths: T 帧对应的语义 .npz 路径（与 diffusion 帧一一对应）。
        output_dir: 输出根目录。
        cam_idx: 从 npz 中取第几个相机（对应 arr_0 ~ arr_5）。
        target_h, target_w: 输出图像尺寸（与原始 NuScenes 对齐）。
        ego_poses: (T, 4, 4) ego-to-global 变换矩阵列表（可选）。
        intrinsic: (3, 3) 相机内参（可选）。
        extrinsic: (4, 4) camera-to-ego 外参（可选）。
    """
    scene_root = os.path.join(output_dir, scene_id)
    img_dir = os.path.join(scene_root, "images")
    sky_dir = os.path.join(scene_root, "sky_masks")
    dyn_dir = os.path.join(scene_root, "fine_dynamic_masks", "all")

    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(sky_dir, exist_ok=True)
    os.makedirs(dyn_dir, exist_ok=True)

    T = len(diffusion_image_paths)
    for t in range(T):
        img = Image.open(diffusion_image_paths[t]).convert("RGB")
        img = img.resize((target_w, target_h), Image.Resampling.BICUBIC)
        img.save(os.path.join(img_dir, f"{t:03d}_0.jpg"))

        if t < len(semantic_npz_paths) and os.path.exists(semantic_npz_paths[t]):
            sky = sky_mask_from_semantic_render(
                semantic_npz_paths[t], cam_idx, target_h, target_w,
            )
            Image.fromarray(sky).save(os.path.join(sky_dir, f"{t:03d}_0.png"))

            dyn = dynamic_mask_from_semantic_render(
                semantic_npz_paths[t], cam_idx, target_h, target_w,
            )
            Image.fromarray(dyn).save(os.path.join(dyn_dir, f"{t:03d}_0.png"))
        else:
            white = np.full((target_h, target_w), 255, dtype=np.uint8)
            Image.fromarray(white).save(os.path.join(sky_dir, f"{t:03d}_0.png"))

    if ego_poses is not None:
        ego_dir = os.path.join(scene_root, "ego_pose")
        os.makedirs(ego_dir, exist_ok=True)
        for t, pose in enumerate(ego_poses):
            np.savetxt(os.path.join(ego_dir, f"{t:03d}.txt"), pose)

    if intrinsic is not None:
        intr_dir = os.path.join(scene_root, "intrinsics")
        os.makedirs(intr_dir, exist_ok=True)
        np.savetxt(os.path.join(intr_dir, "0.txt"), intrinsic)

    if extrinsic is not None:
        extr_dir = os.path.join(scene_root, "extrinsics")
        os.makedirs(extr_dir, exist_ok=True)
        np.savetxt(os.path.join(extr_dir, "0.txt"), extrinsic)

    logger.info(f"Scene {scene_id}: wrote {T} frames to {scene_root}")


def build_from_perform_save_output(
    diffusion_save_dir: str,
    occ_render_dir: str,
    output_dir: str,
    token_list: list[list[str]],
    cam_name: str = "CAM_FRONT",
    target_h: int = 900,
    target_w: int = 1600,
) -> None:
    """从 inference_video.py 的 perform_save_locally 输出目录构建 DGGT 场景。

    perform_save_locally 以 mode="images" 保存时，结构为：
        <save_dir>/images/<dataset>/<scene>/<cam>/<filename>.jpg

    occ_render_dir 结构为（render_eval_condition_gussian.py 输出）：
        <occ_render_dir>/<token>/semantic.npz
        <occ_render_dir>/<token>/depth_data.npz

    Args:
        diffusion_save_dir: 扩散输出 images/ 根目录。
        occ_render_dir: OCC 渲染条件目录。
        output_dir: DGGT 场景输出目录。
        token_list: [[token_frame0, token_frame1, ...], ...] 每个场景的 token 序列。
        cam_name: 使用的相机名称。
        target_h, target_w: 输出分辨率。
    """
    cam_idx = CAM_NAMES.index(cam_name) if cam_name in CAM_NAMES else 0

    for scene_idx, tokens in enumerate(token_list):
        scene_id = f"{scene_idx:03d}"

        diff_paths = []
        sem_paths = []
        for token in tokens:
            img_path = os.path.join(diffusion_save_dir, cam_name, f"{token}.jpg")
            if not os.path.exists(img_path):
                img_path = os.path.join(diffusion_save_dir, f"{token}.jpg")
            diff_paths.append(img_path)

            sem_path = os.path.join(occ_render_dir, token, "semantic.npz")
            sem_paths.append(sem_path)

        build_dggt_scene_from_diffusion(
            scene_id=scene_id,
            diffusion_image_paths=diff_paths,
            semantic_npz_paths=sem_paths,
            output_dir=output_dir,
            cam_idx=cam_idx,
            target_h=target_h,
            target_w=target_w,
        )


def build_from_nuscenes_pkl(
    diffusion_save_dir: str,
    occ_render_dir: str,
    output_dir: str,
    pkl_path: str,
    split: str = "val",
    max_scenes: Optional[int] = None,
    frames_per_scene: int = 20,
    cam_name: str = "CAM_FRONT",
) -> None:
    """从 NuScenes pkl 元数据批量构建 DGGT 场景目录。

    Args:
        diffusion_save_dir: 扩散保存目录（perform_save_locally 输出的 images/ ）。
        occ_render_dir: OCC 渲染条件目录。
        output_dir: DGGT 场景输出目录。
        pkl_path: NuScenes info pkl 路径。
        split: 数据划分（train/val）。
        max_scenes: 最多处理多少个场景。
        frames_per_scene: 每个场景保留帧数。
        cam_name: 使用的相机名称。
    """
    with open(pkl_path, "rb") as f:
        pkl_data = pickle.load(f)

    raw_infos = pkl_data["infos"]
    cam_idx = CAM_NAMES.index(cam_name) if cam_name in CAM_NAMES else 0

    if isinstance(raw_infos, dict):
        scene_groups = raw_infos
    elif isinstance(raw_infos, list):
        scene_groups = {}
        for frame in raw_infos:
            sn = frame.get("scene_token", "unknown")
            scene_groups.setdefault(sn, []).append(frame)
    else:
        raise ValueError(f"Unsupported infos format: {type(raw_infos)}")

    scene_names = sorted(scene_groups.keys())
    if max_scenes:
        scene_names = scene_names[:max_scenes]

    for scene_i, scene_name in enumerate(scene_names):
        frames = scene_groups[scene_name][:frames_per_scene]
        scene_id = f"{scene_i:03d}"

        diff_paths = []
        sem_paths = []
        ego_poses = []

        for frame in frames:
            token = frame["token"]
            cam_data = frame.get("cams", {}).get(cam_name, {})
            img_filename = cam_data.get("data_path", "")
            if img_filename:
                img_filename = os.path.basename(img_filename)

            candidate_paths = [
                os.path.join(diffusion_save_dir, cam_name, img_filename),
                os.path.join(diffusion_save_dir, f"{token}.jpg"),
                os.path.join(diffusion_save_dir, img_filename),
            ]
            diff_path = next((p for p in candidate_paths if os.path.exists(p)), "")
            diff_paths.append(diff_path)

            sem_path = os.path.join(occ_render_dir, token, "semantic.npz")
            sem_paths.append(sem_path)

            from pyquaternion import Quaternion
            e2g = Quaternion(frame["ego2global_rotation"]).transformation_matrix
            e2g[:3, 3] = np.array(frame["ego2global_translation"])
            ego_poses.append(e2g)

        build_dggt_scene_from_diffusion(
            scene_id=scene_id,
            diffusion_image_paths=diff_paths,
            semantic_npz_paths=sem_paths,
            output_dir=output_dir,
            cam_idx=cam_idx,
            ego_poses=ego_poses,
        )

    logger.info(f"Built {len(scene_names)} scenes to {output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Bridge diffusion output to DGGT directory structure")
    parser.add_argument("--diffusion_image_dir", type=str, required=True)
    parser.add_argument("--occ_render_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--pkl_path", type=str, default="")
    parser.add_argument("--split", type=str, default="val")
    parser.add_argument("--cam_name", type=str, default="CAM_FRONT")
    parser.add_argument("--max_scenes", type=int, default=None)
    parser.add_argument("--frames_per_scene", type=int, default=20)
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()

    if args.pkl_path:
        build_from_nuscenes_pkl(
            diffusion_save_dir=args.diffusion_image_dir,
            occ_render_dir=args.occ_render_dir,
            output_dir=args.output_dir,
            pkl_path=args.pkl_path,
            split=args.split,
            max_scenes=args.max_scenes,
            frames_per_scene=args.frames_per_scene,
            cam_name=args.cam_name,
        )
    else:
        logger.error("--pkl_path is required for NuScenes-based construction.")
