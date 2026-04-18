"""OCC → GS 流式推理脚本 — Free-drive 场景生成。

实现"一帧一帧流式生成 + 动静分离 + Novelty Masking"的推理管线。

架构决策:
    采用 Streaming Generation (Option A) 而非 Batch All OCC (Option B)。
    原因:
    1. 动态物体的时空拖影: 合并 40 帧 OCC 会将移动车辆变成时空管道
    2. 闭环仿真的因果律: Free-drive 中未来帧的 OCC 不可知，必须流式处理
    3. BEVEncoder 架构锁死: 密集 2D CNN 绑定 200x200 ego-centric 网格

核心管线 (每帧):
    1. 加载 OCC (.npz) + BEV (.npz) + ego2global
    2. GlobalOccMap 查询 → 计算 decode_mask (novel_static + dynamic)
    3. GeoRefiner 前向推理 (SparseEncoder 全量, Transformer 选择性解码)
    4. GaussianAdapter → 物理参数
    5. GlobalSceneManager.update → 全局池追加 + alpha_t 衰减
    6. 合并 (global_static_ego + dynamic_ego) → gsplat 渲染

参考实现:
    - DGGT inference.py: per-frame rendering loop, alpha_t, concat_list
    - StreetGaussians: parse_camera 场景组装, local→global→camera
    - UniScene save_bev_layout.py: OCC/BEV 数据加载

启动方式:
    python inference.py \\
        --checkpoint checkpoints/epoch_0100.pth \\
        --occ_dir data/occ_output/scene_001/ \\
        --bev_dir data/bev_layout/2hz_200_200_16/val/ \\
        --info_pkl data/nuscenes_infos_temporal_val.pkl \\
        --scene_name scene-0001 \\
        --output_dir output/scene_001/

Open-source reuse references:
- Street Gaussians:
  https://github.com/zju3dv/street_gaussians
- 3D Gaussian Splatting (official):
  https://github.com/graphdeco-inria/gaussian-splatting
"""

from __future__ import annotations

import argparse
import logging
import pickle
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn.functional as F
from gsplat.rendering import rasterization
from pyquaternion import Quaternion
from torch import Tensor

from datasets.voxel_dataset import classify_surface_voxels, load_occ_layout
from models import GeoRefiner
from utils.aggregator import GlobalSceneManager

logger = logging.getLogger("inference")


# =====================================================================
# Coordinate helpers (reuse from train.py)
# =====================================================================

def ego2camera_w2c(sensor2ego: Tensor) -> Tensor:
    """sensor2ego [4, 4] → ego-to-camera (w2c) [4, 4]."""
    return torch.inverse(sensor2ego)


def build_ego2global_matrix(
    translation: np.ndarray, rotation: np.ndarray,
) -> np.ndarray:
    """从 pkl 的 ego2global_translation/rotation 构建 4x4 矩阵。

    参考: UniScene dataset.py 的 ego2global 构建
    """
    E2G = np.eye(4, dtype=np.float32)
    E2G[:3, :3] = Quaternion(rotation).rotation_matrix
    E2G[:3, 3] = np.array(translation, dtype=np.float32)
    return E2G


def build_sensor2ego_matrix(
    translation: np.ndarray, rotation: np.ndarray,
) -> np.ndarray:
    """从 pkl 的 sensor2ego_translation/rotation 构建 4x4 矩阵。"""
    S2E = np.eye(4, dtype=np.float32)
    S2E[:3, :3] = Quaternion(rotation).rotation_matrix
    S2E[:3, 3] = np.array(translation, dtype=np.float32)
    return S2E


# =====================================================================
# Rendering (same as train.py but simplified for inference)
# =====================================================================

@torch.no_grad()
def render_gaussians(
    gs_dict: dict[str, Tensor],
    viewmat: Tensor,
    K: Tensor,
    image_hw: tuple[int, int],
    semantic_dim: int,
) -> dict[str, Tensor]:
    """渲染单个相机视角。

    参考: DGGT inference.py line 236-283 的 per-frame rendering
    """
    device = gs_dict["xyz"].device
    height, width = image_hw

    means = gs_dict["xyz"]
    quats = gs_dict["rot"]
    scales = gs_dict["scale"]
    opacities = gs_dict["opacity"].squeeze(-1)
    sem_feats = gs_dict["sem"]

    colors = sem_feats
    bg_sem = torch.zeros(semantic_dim, device=device)
    bg_sem[0] = 1.0
    backgrounds = bg_sem.unsqueeze(0)

    render_colors, render_alphas, meta = rasterization(
        means=means,
        quats=quats,
        scales=scales,
        opacities=opacities,
        colors=colors,
        viewmats=viewmat.unsqueeze(0),
        Ks=K.unsqueeze(0),
        width=width,
        height=height,
        sh_degree=None,
        render_mode="RGB+ED",
        packed=False,
        backgrounds=backgrounds,
        rasterize_mode="classic",
    )

    rendered = render_colors[0]
    alpha = render_alphas[0]

    semantic = rendered[..., :semantic_dim].permute(2, 0, 1).contiguous()
    depth = rendered[..., semantic_dim:semantic_dim + 1].permute(2, 0, 1).contiguous()
    alpha = alpha.permute(2, 0, 1).contiguous()

    return {"semantic": semantic, "depth": depth, "alpha": alpha}


# =====================================================================
# Data loading helpers
# =====================================================================

def load_scene_info(
    info_pkl: str, scene_name: str,
) -> list[dict[str, Any]]:
    """从 pkl 加载场景的帧信息列表。

    参考: UniScene dataset.py / save_bev_layout.py 的数据加载
    """
    with open(info_pkl, "rb") as f:
        raw = pickle.load(f)

    if "infos" in raw:
        raw_infos = raw["infos"]
    else:
        raw_infos = raw

    if isinstance(raw_infos, dict):
        if scene_name not in raw_infos:
            raise KeyError(
                f"Scene '{scene_name}' not found. "
                f"Available: {list(raw_infos.keys())[:10]}..."
            )
        frames = raw_infos[scene_name]
        frames.sort(key=lambda x: x.get("timestamp", 0))
        return frames

    if isinstance(raw_infos, list):
        scene_frames = [f for f in raw_infos if f.get("scene_name") == scene_name]
        if not scene_frames:
            raise KeyError(f"Scene '{scene_name}' not found in info list.")
        scene_frames.sort(key=lambda x: x.get("timestamp", 0))
        return scene_frames

    raise ValueError(f"Unrecognized pkl format: {type(raw_infos)}")


def load_frame_data(
    frame_info: dict[str, Any],
    occ_dir: Path,
    bev_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    """加载单帧的 OCC + BEV + 相机参数。

    Returns:
        字典包含:
        - coords: [N, 3] int tensor (表面体素坐标)
        - sem_labels: [N] long tensor
        - voxel_types: [N] uint8 tensor
        - bev_map: [1, 18, 200, 200] float tensor
        - ego2global: [4, 4] float tensor
        - sensor2ego: [V, 4, 4] float tensor
        - intrinsics: [V, 3, 3] float tensor
        - token: str
        - timestamp: float
    """
    token = frame_info["token"]

    # 1. OCC 加载 + 表面提取
    occ_path = occ_dir / f"{token}" / "labels.npz"
    if not occ_path.exists():
        occ_path = occ_dir / f"{token}.npz"

    with np.load(str(occ_path)) as npz:
        if "semantics" in npz:
            sem_grid = npz["semantics"].astype(np.int64)
        elif "arr_0" in npz:
            sem_grid = npz["arr_0"].astype(np.int64)
        else:
            raise KeyError(f"Unknown OCC format: {list(npz.keys())}")

    coords_np, labels_np, types_np = classify_surface_voxels(sem_grid)

    # 2. BEV 加载
    bev_path = bev_dir / f"{token}.npz"
    bev_map = load_occ_layout(str(bev_path))
    bev_tensor = torch.from_numpy(bev_map.astype(np.float32))
    if bev_tensor.dim() == 2:
        bev_tensor = bev_tensor.unsqueeze(0)

    # 3. ego2global
    E2G = build_ego2global_matrix(
        frame_info["ego2global_translation"],
        frame_info["ego2global_rotation"],
    )

    # 4. 相机参数
    cam_names = [
        "CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_RIGHT",
        "CAM_BACK", "CAM_BACK_LEFT", "CAM_FRONT_LEFT",
    ]
    sensor2ego_list: list[np.ndarray] = []
    intrinsics_list: list[np.ndarray] = []

    cams = frame_info.get("cams", {})
    for cam_name in cam_names:
        cam_info = cams[cam_name]
        S2E = build_sensor2ego_matrix(
            cam_info["sensor2ego_translation"],
            cam_info["sensor2ego_rotation"],
        )
        sensor2ego_list.append(S2E)
        intrinsics_list.append(np.array(cam_info["cam_intrinsic"], dtype=np.float32))

    return {
        "coords": torch.from_numpy(coords_np).to(device),
        "sem_labels": torch.from_numpy(labels_np).to(device),
        "voxel_types": torch.from_numpy(types_np).to(device),
        "bev_map": bev_tensor.unsqueeze(0).to(device),
        "ego2global": torch.from_numpy(E2G).to(device),
        "sensor2ego": torch.from_numpy(np.stack(sensor2ego_list)).to(device),
        "intrinsics": torch.from_numpy(np.stack(intrinsics_list)).to(device),
        "token": token,
        "timestamp": frame_info.get("timestamp", 0.0),
    }


# =====================================================================
# Main streaming inference
# =====================================================================

@torch.no_grad()
def streaming_inference(
    model: GeoRefiner,
    scene_frames: list[dict[str, Any]],
    occ_dir: Path,
    bev_dir: Path,
    output_dir: Path,
    device: torch.device,
    semantic_dim: int = 20,
    image_hw: tuple[int, int] = (448, 784),
    render_views: Optional[list[int]] = None,
    opacity_threshold: float = 0.05,
) -> None:
    """流式推理主循环。

    管线 (每帧):
        ┌──────────────────────────────────────────────────────┐
        │ Frame t arrives                                       │
        │  1. Load OCC + BEV + ego2global                      │
        │  2. classify_surface_voxels → coords, sem_labels     │
        │  3. manager.compute_decode_mask → novel + dynamic    │
        │  4. GeoRefiner(all_voxels, decode_mask=mask)         │
        │     SparseEncoder: ALL voxels (full context)         │
        │     BudgetAwareGaussianDecoder: only decode_mask voxels │
        │  5. GaussianAdapter → physical GS params             │
        │  6. Opacity pruning (threshold=0.05)                 │
        │  7. manager.update → global static + dynamic merge   │
        │  8. Per-view gsplat rendering                         │
        │  9. Save renders                                      │
        └──────────────────────────────────────────────────────┘

    参考:
        DGGT inference.py: 完整的 per-frame rendering loop (line 236-283)
        StreetGaussians: parse_camera → render_kernel 组装
    """
    model.eval()
    raw_model = model

    manager = GlobalSceneManager(
        voxel_size=0.4,
        occ_origin=(-40.0, -40.0, -1.0),
    ).to(device)

    if render_views is None:
        render_views = list(range(6))

    output_dir.mkdir(parents=True, exist_ok=True)

    total_gaussians_generated = 0

    for frame_idx, frame_info in enumerate(scene_frames):
        # --- 1. 数据加载 ---
        data = load_frame_data(frame_info, occ_dir, bev_dir, device)

        coords = data["coords"]
        sem_labels = data["sem_labels"]
        bev_map = data["bev_map"]
        ego2global = data["ego2global"]
        timestamp = float(data["timestamp"])

        N = coords.shape[0]
        if N == 0:
            logger.warning("Frame %d: no surface voxels, skipping.", frame_idx)
            continue

        batch_idxs = torch.zeros(N, dtype=torch.long, device=device)

        # --- 2. Novelty Masking ---
        decode_mask, novel_static_mask = manager.compute_decode_mask(
            coords, sem_labels, ego2global,
        )

        n_decode = decode_mask.sum().item()
        if n_decode == 0:
            logger.info(
                "Frame %d [%s]: all voxels seen, skip decoding.",
                frame_idx, data["token"][:8],
            )
            continue

        # --- 3. GeoRefiner 前向推理 ---
        raw_outputs = raw_model(
            sem_ids=sem_labels,
            coords=coords,
            bev_map=bev_map,
            batch_idxs=batch_idxs,
            decode_mask=decode_mask,
        )

        # --- 4. GaussianAdapter ---
        decode_coords = coords[decode_mask]
        gs_dict = raw_model.gaussian_adapter(raw_outputs, decode_coords)

        # --- 5. Light-style combined pruning ---
        from models.gaussian_adapter import GaussianAdapter
        gs_dict = GaussianAdapter.prune_by_combined_score(gs_dict, opacity_threshold)

        total_gaussians_generated += gs_dict["xyz"].shape[0]

        # --- 6. 全局更新 ---
        sem_ids_decode = sem_labels[decode_mask]
        novel_mask_for_decode = novel_static_mask[decode_mask]

        merged_gs = manager.update(
            new_gs=gs_dict,
            sem_ids_decode=sem_ids_decode,
            timestamp=timestamp,
            ego2global=ego2global,
            coords_decode=decode_coords,
            novel_static_mask_decode=novel_mask_for_decode,
        )

        # --- 7. Per-view 渲染 ---
        if merged_gs["xyz"].shape[0] == 0:
            logger.warning("Frame %d: empty scene after merge.", frame_idx)
            continue

        frame_dir = output_dir / f"frame_{frame_idx:04d}"
        frame_dir.mkdir(exist_ok=True)

        cam_names = [
            "CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_RIGHT",
            "CAM_BACK", "CAM_BACK_LEFT", "CAM_FRONT_LEFT",
        ]

        for v_idx in render_views:
            s2e = data["sensor2ego"][v_idx]
            w2c = ego2camera_w2c(s2e)
            K_cam = data["intrinsics"][v_idx]

            # 渲染分辨率缩放 intrinsics
            orig_h, orig_w = 900, 1600
            target_h, target_w = image_hw
            K_scaled = K_cam.clone()
            K_scaled[0] *= target_w / orig_w
            K_scaled[1] *= target_h / orig_h

            render_out = render_gaussians(
                gs_dict=merged_gs,
                viewmat=w2c,
                K=K_scaled,
                image_hw=image_hw,
                semantic_dim=semantic_dim,
            )

            # 保存渲染结果
            save_path = frame_dir / f"{cam_names[v_idx]}.npz"
            np.savez_compressed(
                str(save_path),
                semantic=render_out["semantic"].cpu().numpy(),
                depth=render_out["depth"].cpu().numpy(),
                alpha=render_out["alpha"].cpu().numpy(),
            )

        # --- 8. 日志 ---
        logger.info(
            "Frame %d/%d [%s]: decode=%d/%d, "
            "new_gs=%d, static_pool=%d, seen_voxels=%d",
            frame_idx + 1,
            len(scene_frames),
            data["token"][:8],
            n_decode,
            N,
            gs_dict["xyz"].shape[0],
            manager.get_num_static_points(),
            manager.get_num_seen_voxels(),
        )

    logger.info(
        "Inference complete: %d frames, %d total gaussians generated, "
        "%d static pool, %d seen voxels.",
        len(scene_frames),
        total_gaussians_generated,
        manager.get_num_static_points(),
        manager.get_num_seen_voxels(),
    )


# =====================================================================
# CLI
# =====================================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="OCC→GS Streaming Inference")

    p.add_argument("--checkpoint", type=str, required=True,
                    help="GeoRefiner 模型权重路径")
    p.add_argument("--occ_dir", type=str, required=True,
                    help="OCC .npz 文件目录")
    p.add_argument("--bev_dir", type=str, required=True,
                    help="BEV layout .npz 文件目录")
    p.add_argument("--info_pkl", type=str, required=True,
                    help="nuScenes 信息 pkl 路径")
    p.add_argument("--scene_name", type=str, required=True,
                    help="要推理的场景名称")
    p.add_argument("--output_dir", type=str, default="./output/inference/")

    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--num_queries", type=int, default=16)
    p.add_argument("--semantic_dim", type=int, default=20)
    p.add_argument("--num_classes", type=int, default=20)

    p.add_argument("--image_h", type=int, default=448)
    p.add_argument("--image_w", type=int, default=784)
    p.add_argument("--render_views", type=str, default="0,1,2,3,4,5",
                    help="逗号分隔的相机索引 (0=FRONT, ...)")

    p.add_argument("--opacity_threshold", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)

    return p.parse_args()


def main() -> None:
    args = parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- 模型加载 ---
    logger.info("Loading model from %s", args.checkpoint)
    model = GeoRefiner(
        num_classes=args.num_classes,
        dim=args.dim,
        num_queries=args.num_queries,
        semantic_dim=args.semantic_dim,
    ).to(device)

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(ckpt["model"], strict=False)
    model.eval()
    logger.info("Model loaded successfully.")

    # --- 场景信息 ---
    scene_frames = load_scene_info(args.info_pkl, args.scene_name)
    logger.info("Scene '%s': %d frames", args.scene_name, len(scene_frames))

    # --- 推理 ---
    render_views = [int(x) for x in args.render_views.split(",")]

    streaming_inference(
        model=model,
        scene_frames=scene_frames,
        occ_dir=Path(args.occ_dir),
        bev_dir=Path(args.bev_dir),
        output_dir=Path(args.output_dir),
        device=device,
        semantic_dim=args.semantic_dim,
        image_hw=(args.image_h, args.image_w),
        render_views=render_views,
        opacity_threshold=args.opacity_threshold,
    )


if __name__ == "__main__":
    main()
