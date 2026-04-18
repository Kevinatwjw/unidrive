"""在线级联训练：OCC 条件 → 扩散 RGB → DGGT 4D 重建。

Phase 1（默认）：
    扩散模型（DiffusionEngine）冻结，每步在线生成 RGB；
    DGGT（VGGT）仅训练 gs_head / instance_head / sky_model。

Phase 2（--phase2_start 指定步数后自动切换）：
    解冻扩散模型的 ControlNet encoder（及可选 temporal layers），
    交替训练扩散模型与 DGGT：
        - DGGT step: 冻结扩散模型，用 diffusion 采样 RGB 训练 DGGT heads
        - Diffusion step: 冻结 DGGT，用 DGGT 渲染结果做 denoising loss 微调扩散模型
    这样 DGGT 的 3D 一致性信号可以反向指导扩散模型生成更一致的多视角纹理。

数据流：
    1. OccConditionLoader 从已渲染的 .npz 读取 depth + semantic
    2. 按 inference_video.py 的 load_img 方式处理成扩散模型条件格式 (V, T, 3, H, W)
    3. 扩散模型 do_sample_occ 流程生成 RGB (Phase 1 冻结 no_grad)
    4. 从 OCC semantic 投影 sky_mask + dynamic_mask
    5. [可选] 加载对应的真实 NuScenes 图片（通过 token→cam 映射）
    6. resize_and_crop_to_dggt → 构造 DGGT batch dict（DATA_PREP_AND_USAGE.md §7.2）
    7. DGGT 前向 → GS 渲染 → L1 + sky + lifespan + dynamic + LPIPS → 反传
       + [可选] 混合真实 GT loss（L1 + LPIPS，权重由 --real_gt_weight 控制）
    8. [Phase 2] DGGT 渲染结果 → encode_first_stage → 加噪 → denoiser → loss → 反传到扩散模型

显存策略：
    - 扩散推理 → 推完后卸载到 CPU（lowvram 模式）
    - DGGT 训练 → float32
    - Phase 2：扩散模型驻留 GPU（需要保留梯度），显存需求更高

预训练权重说明：
    - --diffusion_ckpt: UniScene 扩散模型预训练权重
        下载: https://huggingface.co/Arlolo0/UniScene/resolve/main/video_pretrained.safetensors
        放到: ckpt/Video/video_pretrained.safetensors
    - --dggt_ckpt: 可选两种（推荐用 Waymo 训练好的完整模型做微调）
        (a) VGGT backbone 预训练（从零训练 heads）:
            下载: https://huggingface.co/facebook/VGGT-1B/resolve/main/model.pt
            放到: dggt/pretrained/model.pt
        (b) DGGT Waymo 训练好的完整模型（推荐，微调更快收敛）:
            下载: https://huggingface.co/xiaomi-research/dggt/resolve/main/model_latest_waymo.pt
            放到: dggt/pretrained/model_latest_waymo.pt

用法：
    # Phase 1 only（推荐：用 Waymo 预训练的 DGGT 做微调）
    torchrun --nproc_per_node=1 train_cascade.py \\
        --occ_render_dir ./data/results/video/render_maps_gen_ori/val \\
        --pkl_path ./data/annos/video_pickle_data.pkl \\
        --diffusion_config configs/example/nusc_mv.yaml \\
        --diffusion_ckpt ckpt/Video/video_pretrained.safetensors \\
        --dggt_ckpt dggt/pretrained/model_latest_waymo.pt \\
        --log_dir ./logs/cascade

    # Phase 1 → Phase 2 at step 5000
    torchrun --nproc_per_node=1 train_cascade.py \\
        --occ_render_dir ./data/results/video/render_maps_gen_ori/val \\
        --pkl_path ./data/annos/video_pickle_data.pkl \\
        --diffusion_config configs/example/nusc_mv.yaml \\
        --diffusion_ckpt ckpt/Video/video_pretrained.safetensors \\
        --dggt_ckpt dggt/pretrained/model_latest_waymo.pt \\
        --log_dir ./logs/cascade \\
        --phase2_start 5000 --phase2_diffusion_lr 1e-6

    # 恢复 Phase 2 训练（加载之前的微调权重）
    torchrun --nproc_per_node=1 train_cascade.py \\
        --occ_render_dir ./data/results/video/render_maps_gen_ori/val \\
        --pkl_path ./data/annos/video_pickle_data.pkl \\
        --diffusion_ckpt ckpt/Video/video_pretrained.safetensors \\
        --diffusion_finetuned_ckpt logs/cascade/ckpt/diffusion_finetuned_latest.pt \\
        --dggt_ckpt logs/cascade/ckpt/model_latest.pt \\
        --log_dir ./logs/cascade \\
        --phase2_start 0

    # 启用真实 NuScenes GT 图片作为额外监督（混合 loss）
    torchrun --nproc_per_node=1 train_cascade.py \\
        --occ_render_dir ./data/results/video/render_maps_gen_ori/val \\
        --pkl_path ./data/annos/video_pickle_data.pkl \\
        --diffusion_config configs/example/nusc_mv.yaml \\
        --diffusion_ckpt ckpt/Video/video_pretrained.safetensors \\
        --dggt_ckpt dggt/pretrained/model_latest_waymo.pt \\
        --log_dir ./logs/cascade \\
        --use_real_gt --real_gt_weight 0.3 --nuscenes_data_root ./data/nuscenes/

Pose 说明：
    扩散模型中的 pose（来自 pkl → NuScenes SDK）仅用于噪声初始化 Warping，
    不传入 DGGT。DGGT 是 pose-free 的：它从输入图片自行预测
    extrinsics/intrinsics（通过 pose_encoding_to_extri_intri），
    因此不需要任何外部 pose 数据。
"""

import argparse
import copy
import logging
import math
import os
import pickle
import random
import sys

import cv2
import lpips
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import torchvision.transforms as T
from einops import rearrange
from omegaconf import OmegaConf
from PIL import Image
from safetensors.torch import load_file as load_safetensors
from torch import autocast
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from tqdm import tqdm

from vwm.util import instantiate_from_config

logger = logging.getLogger(__name__)

# =====================================================================
# 常量
# =====================================================================

DGGT_TARGET_W = 518
NUSCENES_DYNAMIC_SEM_IDS = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10}

CAM_NAMES = [
    "CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_RIGHT",
    "CAM_BACK", "CAM_BACK_LEFT", "CAM_FRONT_LEFT",
]

# =====================================================================
# §1  扩散模型加载（忠实于 sample_utils.py）
# =====================================================================


def load_diffusion_model(
    config_path: str,
    ckpt_path: str,
    device: str = "cuda",
    finetuned_ckpt: str | None = None,
) -> torch.nn.Module:
    """加载扩散模型预训练权重，与 train.py 的加载逻辑对齐。

    Args:
        config_path: 模型配置 yaml 路径。
        ckpt_path: 预训练权重路径（safetensors / ckpt / bin）。
        device: 目标设备。
        finetuned_ckpt: 可选的 Phase 2 微调增量权重路径，
            会在加载基础权重后覆盖对应参数。
    """
    config = OmegaConf.load(config_path)
    model = instantiate_from_config(config.model)

    if ckpt_path.endswith("safetensors"):
        svd = load_safetensors(ckpt_path)
    elif ckpt_path.endswith("ckpt"):
        svd = torch.load(ckpt_path, map_location="cpu")["state_dict"]
    elif ckpt_path.endswith("bin"):
        svd = torch.load(ckpt_path, map_location="cpu")
        for k in list(svd.keys()):
            if "_forward_module" in k:
                svd[k.replace("_forward_module.", "")] = svd[k]
            del svd[k]
    else:
        raise NotImplementedError(f"Unsupported checkpoint format: {ckpt_path}")

    # 与 train.py L608-610 一致：如果从 SVD-XT 基础模型加载，
    # 需要复制 time_embed → cond_time_stack_embed
    for k in list(svd.keys()):
        if "time_embed" in k and k.replace("time_embed", "cond_time_stack_embed") not in svd:
            svd[k.replace("time_embed", "cond_time_stack_embed")] = svd[k]

    missing, unexpected = model.load_state_dict(svd, strict=False)

    # 与 train.py L629-634 一致：用 EMA 权重回填缺失的 key
    for miss_k in missing:
        ema_name = miss_k.replace(".", "").replace(
            "modeldiffusion_model", "model_ema.diffusion_model",
        )
        if ema_name in svd:
            svd[miss_k] = svd[ema_name]
            logger.info(f"Fill {miss_k} with EMA key {ema_name}")
    missing, unexpected = model.load_state_dict(svd, strict=False)

    missing_non_ema = [k for k in missing if "model_ema" not in k]
    logger.info(
        f"Diffusion model loaded: "
        f"{len(missing_non_ema)} missing (non-EMA), "
        f"{len(unexpected)} unexpected keys"
    )
    if missing_non_ema:
        logger.warning(f"Missing non-EMA keys: {missing_non_ema[:10]}...")

    # 如果有 Phase 2 微调过的增量权重，覆盖到模型上
    if finetuned_ckpt and os.path.exists(finetuned_ckpt):
        ft_state = torch.load(finetuned_ckpt, map_location="cpu")
        loaded_count = 0
        for name, param in model.named_parameters():
            if name in ft_state:
                param.data.copy_(ft_state[name])
                loaded_count += 1
        logger.info(
            f"Loaded Phase 2 finetuned weights from {finetuned_ckpt}: "
            f"{loaded_count}/{len(ft_state)} params applied"
        )

    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad = False
    return model


# =====================================================================
# §2  OCC 条件加载（忠实于 inference_video.py 的 load_img）
# =====================================================================


def load_occ_from_npz(
    npz_path: str,
    cam_idx: int,
    target_h: int,
    target_w: int,
    flag: str = "semantic",
) -> torch.Tensor:
    """从 .npz 读取单相机的 OCC 条件，与 inference_video.py load_img 对齐。

    Args:
        npz_path: semantic.npz 或 depth_data.npz 路径。
        cam_idx: 相机在 npz 中的索引（arr_0 ~ arr_5）。
        target_h: 目标高度（如 256）。
        target_w: 目标宽度（如 512）。
        flag: "semantic" 或 "depth"。

    Returns:
        (3, target_h, target_w) tensor。
    """
    data = np.load(npz_path, allow_pickle=True)
    arr = data[f"arr_{cam_idx}"]
    img = Image.fromarray(np.array(arr, dtype=np.uint8))

    if img.mode != "RGB":
        img = img.convert("RGB")

    ori_w, ori_h = img.size
    if ori_w / ori_h > target_w / target_h:
        tmp_w = int(target_w / target_h * ori_h)
        left = (ori_w - tmp_w) // 2
        right = (ori_w + tmp_w) // 2
        img = img.crop((left, 0, right, ori_h))
    elif ori_w / ori_h < target_w / target_h:
        tmp_h = int(target_h / target_w * ori_w)
        top = (ori_h - tmp_h) // 2
        bottom = (ori_h + tmp_h) // 2
        img = img.crop((0, top, ori_w, bottom))

    img = img.resize((target_w, target_h), resample=Image.NEAREST)

    if img.mode != "RGB":
        img = img.convert("RGB")

    tensor = torch.from_numpy(np.array(img)).permute(2, 0, 1)

    if flag == "depth":
        tensor = tensor.float()
        tensor = (tensor / 100.0) * 2.0
        if cam_idx in [3, 4, 2]:
            tensor = tensor - 1.0
        tensor = torch.clamp(tensor, min=-1.0 if cam_idx in [3, 4, 2] else 1e-4)
    # semantic: 保持整数值即可

    return tensor


def load_occ_conditions_for_frame(
    occ_render_dir: str,
    token: str,
    num_cameras: int,
    target_h: int,
    target_w: int,
) -> tuple[torch.Tensor, torch.Tensor, list[np.ndarray]]:
    """加载单帧所有相机的 OCC 条件。

    Returns:
        (semantic_cams, depth_cams, semantic_argmax_list)
        - semantic_cams: (V, 3, H, W) tensor
        - depth_cams: (V, 3, H, W) tensor
        - semantic_argmax_list: V 个 (H_raw, W_raw) ndarray（用于构造 sky/dynamic mask）
    """
    sem_path = os.path.join(occ_render_dir, token, "semantic.npz")
    depth_path = os.path.join(occ_render_dir, token, "depth_data.npz")

    sem_tensors = []
    depth_tensors = []
    sem_argmax_list = []

    for cam_idx in range(num_cameras):
        sem_t = load_occ_from_npz(sem_path, cam_idx, target_h, target_w, flag="semantic")
        sem_tensors.append(sem_t)

        sem_raw = np.load(sem_path, allow_pickle=True)[f"arr_{cam_idx}"]
        sem_argmax_list.append(np.array(sem_raw, dtype=np.uint8))

        if os.path.exists(depth_path):
            dep_t = load_occ_from_npz(depth_path, cam_idx, target_h, target_w, flag="depth")
        else:
            dep_t = torch.zeros_like(sem_t, dtype=torch.float32)
        depth_tensors.append(dep_t)

    return torch.stack(sem_tensors), torch.stack(depth_tensors), sem_argmax_list


# =====================================================================
# §3  扩散模型在线推理（忠实于 sample_utils.do_sample_occ 流程）
# =====================================================================


def diffusion_generate_rgb(
    model: torch.nn.Module,
    occ_semantic_seq: torch.Tensor,
    occ_depth_seq: torch.Tensor,
    cond_images: torch.Tensor,
    num_frames: int,
    num_cameras: int,
    device: str = "cuda",
    cfg_scale: float = 2.5,
    n_steps: int = 50,
) -> torch.Tensor:
    """从 OCC 条件在线生成 RGB，与 do_sample_occ 流程一致。

    Args:
        model: DiffusionEngine（已 eval）。
        occ_semantic_seq: (V, T, 3, H, W) 语义条件。
        occ_depth_seq: (V, T, 3, H, W) 深度条件。
        cond_images: (V, T, 3, H, W) 首帧真实图像（用于 cond_frames）。
        num_frames: 每轮帧数（如 8）。
        num_cameras: 相机数（如 6）。

    Returns:
        (V*T, 3, H, W) 生成 RGB，值域 [0, 1]。
    """
    from sample_utils import (
        get_condition,
        init_embedder_options,
        init_sampling,
        load_model,
        unload_model,
    )

    unique_keys = set([x.input_key for x in model.conditioner.embedders])
    value_dict = init_embedder_options(unique_keys)

    cond_img = cond_images[:, 0:1, ...]
    value_dict["cond_frames_without_noise"] = cond_img
    value_dict["cond_frames"] = cond_img
    value_dict["cond_aug"] = 0.0
    value_dict["occ_semantic"] = occ_semantic_seq[:, :num_frames, ...]
    value_dict["occ_depth"] = occ_depth_seq[:, :num_frames, ...]

    sampler = init_sampling(
        guider="VanillaCFG",
        steps=n_steps,
        cfg_scale=cfg_scale,
        num_frames=num_frames,
    )

    uc_keys = [
        "cond_frames", "cond_frames_without_noise",
        "command", "trajectory", "speed", "angle", "goal",
        "occ_semantic", "occ_depth",
    ]

    images_flat = rearrange(cond_images, "v t c h w -> (v t) c h w")

    with torch.no_grad(), autocast(device), model.ema_scope("CascadeSampling"):
        c, uc = get_condition(model, value_dict, num_frames, uc_keys, device)
        load_model(model.first_stage_model)
        z = model.encode_first_stage(images_flat[:num_frames * num_cameras])

        initial_cond_mask = torch.zeros((num_cameras, num_frames), device=device)
        initial_cond_mask[:, [0, 1]] = 1
        initial_cond_mask = rearrange(initial_cond_mask, "n f -> (n f)")

        noise = torch.randn_like(z)

        def denoiser(x, sigma, cond, cond_mask):
            return model.denoiser(model.model, x, sigma, cond, cond_mask)

        load_model(model.denoiser)
        load_model(model.model)

        sample = sampler(
            denoiser, noise, cond=c, uc=uc,
            cond_frame=z, cond_mask=initial_cond_mask,
        )

        sample_flatten = rearrange(sample, "(v t) c h w -> v t c h w", v=num_cameras, t=num_frames)
        z_flatten = rearrange(z, "(v t) c h w -> v t c h w", v=num_cameras, t=num_frames)
        sample_flatten[:, 0] = z_flatten[:, 0]
        sample = rearrange(sample_flatten, "v t c h w -> (v t) c h w")

        samples_x = model.decode_first_stage(sample)
        samples_rgb = torch.clamp((samples_x + 1.0) / 2.0, min=0.0, max=1.0)

    unload_model(model.conditioner)
    unload_model(model.model)
    unload_model(model.denoiser)

    return samples_rgb


# =====================================================================
# §4  DGGT batch 在线构造（DATA_PREP_AND_USAGE.md §7.2）
# =====================================================================


def resize_and_crop_to_dggt(tensor: torch.Tensor) -> torch.Tensor:
    """与 dggt/datasets/dataset.py load_and_preprocess_images 行为一致。

    W 固定为 518，H 按宽高比保持 14 的倍数；若 H > 518 则中心裁剪。
    **不做 padding**（原始 DGGT 不 pad）。

    Args:
        tensor: (N, C, H, W)，值域 [0, 1]。

    Returns:
        (N, C, new_H, 518)，new_H 为 14 的倍数且 <=518。
    """
    if tensor.dim() == 3:
        tensor = tensor.unsqueeze(0)

    h, w = tensor.shape[-2], tensor.shape[-1]
    new_w = DGGT_TARGET_W
    new_h = round(h * (new_w / w) / 14) * 14

    tensor = F.interpolate(
        tensor.float(), size=(new_h, new_w),
        mode="bilinear", align_corners=False,
    )

    if new_h > DGGT_TARGET_W:
        start_y = (new_h - DGGT_TARGET_W) // 2
        tensor = tensor[:, :, start_y : start_y + DGGT_TARGET_W, :]

    return tensor.clamp(0.0, 1.0)


def sky_mask_from_semantic(
    semantic_argmax: np.ndarray,
    target_h: int,
    target_w: int,
) -> torch.Tensor:
    """OCC class 0 = background ≈ 天空。DGGT 约定 0=天空, >0=非天空。"""
    sky_region = (semantic_argmax == 0).astype(np.uint8) * 255
    sky_resized = cv2.resize(sky_region, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
    non_sky = (255 - sky_resized).astype(np.float32) / 255.0
    return torch.from_numpy(non_sky)


def dynamic_mask_from_semantic(
    semantic_argmax: np.ndarray,
    target_h: int,
    target_w: int,
    dynamic_ids: set[int] | None = None,
) -> torch.Tensor:
    """从 OCC 语义 ID 生成粗动态 mask。"""
    if dynamic_ids is None:
        dynamic_ids = NUSCENES_DYNAMIC_SEM_IDS
    dyn = np.isin(semantic_argmax, list(dynamic_ids)).astype(np.uint8) * 255
    dyn_resized = cv2.resize(dyn, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
    return torch.from_numpy(dyn_resized.astype(np.float32) / 255.0)


def build_dggt_batch(
    rgb_frames: torch.Tensor,
    semantic_argmax_per_frame: list[list[np.ndarray]],
    timestamps: np.ndarray,
    cam_idx: int,
    device: torch.device,
    gt_real_images: torch.Tensor | None = None,
) -> dict[str, torch.Tensor | list]:
    """从扩散 RGB + OCC semantic 构造 DGGT batch（不落盘）。

    Args:
        rgb_frames: (S, 3, H_diff, W_diff) 扩散输出 RGB，[0,1]。
        semantic_argmax_per_frame: 外层长度 S，内层长度 V 或只取单视角。
        timestamps: (S,) 归一化时间戳。
        cam_idx: 用于生成 sky/dynamic mask 的相机索引。
        device: 目标设备。
        gt_real_images: 可选 (S, 3, H_diff, W_diff) 真实 NuScenes RGB，[0,1]。
            如果提供，会经过 resize_and_crop_to_dggt 后存入 batch["gt_images"]，
            用于混合 GT loss。

    Returns:
        DGGT mode=1 训练的 batch dict。包含可选的 "gt_images" 键。
    """
    S = rgb_frames.shape[0]

    images = resize_and_crop_to_dggt(rgb_frames)
    _, _, dggt_h, dggt_w = images.shape
    images = images.unsqueeze(0).to(device)

    sky_list = []
    dyn_list = []
    for t in range(S):
        sem = semantic_argmax_per_frame[t]
        if isinstance(sem, list):
            sem = sem[cam_idx]
        sky = sky_mask_from_semantic(sem, dggt_h, dggt_w)
        dyn = dynamic_mask_from_semantic(sem, dggt_h, dggt_w)
        sky_list.append(sky)
        dyn_list.append(dyn)

    sky_stack = torch.stack(sky_list)
    masks = sky_stack.unsqueeze(1).expand(-1, 3, -1, -1)
    masks = masks.unsqueeze(0).to(device)

    dyn_stack = torch.stack(dyn_list)
    dyn_tensor = dyn_stack.unsqueeze(1).expand(-1, 3, -1, -1)
    dyn_tensor = dyn_tensor.unsqueeze(0).to(device)

    ts = torch.from_numpy(np.asarray(timestamps, dtype=np.float32)).to(device)

    batch = {
        "images": images,
        "masks": masks,
        "timestamps": [ts],
        "dynamic_mask": dyn_tensor,
    }

    if gt_real_images is not None:
        gt_dggt = resize_and_crop_to_dggt(gt_real_images)
        batch["gt_images"] = gt_dggt.unsqueeze(0).to(device)

    return batch


# =====================================================================
# §5  OCC 条件数据索引
# =====================================================================


def load_real_image(
    image_path: str,
    target_h: int,
    target_w: int,
) -> torch.Tensor:
    """加载真实 NuScenes 图片并 resize 到指定尺寸。

    与 inference_video.py 的 load_img(flag="image") 逻辑一致：
    先按宽高比中心裁剪，再 resize 到 target 尺寸。

    Returns:
        (3, target_h, target_w)，值域 [0, 1]。
    """
    img = Image.open(image_path).convert("RGB")
    ori_w, ori_h = img.size

    if ori_w / ori_h > target_w / target_h:
        tmp_w = int(target_w / target_h * ori_h)
        left = (ori_w - tmp_w) // 2
        img = img.crop((left, 0, left + tmp_w, ori_h))
    elif ori_w / ori_h < target_w / target_h:
        tmp_h = int(target_h / target_w * ori_w)
        top = (ori_h - tmp_h) // 2
        img = img.crop((0, top, ori_w, top + tmp_h))

    img = img.resize((target_w, target_h), resample=Image.LANCZOS)
    return torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0


class OccConditionLoader:
    """从 render_eval_condition_gussian.py 已渲染的 .npz 采样训练序列。

    同时支持返回对应的真实 NuScenes 图片路径（用于 GT loss）。
    """

    def __init__(
        self,
        occ_render_dir: str,
        pkl_path: str,
        cam_idx: int = 0,
        sequence_length: int = 4,
        num_cameras: int = 6,
        target_h: int = 256,
        target_w: int = 512,
        nuscenes_data_root: str = "./data/nuscenes/",
    ) -> None:
        self.occ_render_dir = occ_render_dir
        self.cam_idx = cam_idx
        self.sequence_length = sequence_length
        self.num_cameras = num_cameras
        self.target_h = target_h
        self.target_w = target_w
        self.nuscenes_data_root = nuscenes_data_root

        with open(pkl_path, "rb") as f:
            pkl_data = pickle.load(f)

        occ_samples_map: dict | None = pkl_data.get("anno_file_occ", None)

        self.token_to_cam_images: dict[str, dict[str, str]] = {}
        if occ_samples_map:
            for img_path, token_path in occ_samples_map.items():
                token = token_path.split("/")[0]
                parts = img_path.split("/")
                if len(parts) >= 2:
                    cam_name = parts[-2]
                    self.token_to_cam_images.setdefault(token, {})[cam_name] = img_path

        if "infos" in pkl_data:
            raw_infos = pkl_data["infos"]
            self.frames: list[dict] = []
            if isinstance(raw_infos, dict):
                for _scene_name, frame_list in raw_infos.items():
                    for frame in frame_list:
                        self.frames.append(frame)
            elif isinstance(raw_infos, list):
                self.frames = raw_infos
        elif "occ_samples" in pkl_data:
            self.frames = []
            occ_samples = pkl_data.get("anno_file_occ", {})
            for key, token_path in occ_samples.items():
                token_folder = token_path.split("/")[0]
                self.frames.append({
                    "token": token_folder,
                    "_key": key,
                })
        else:
            raise ValueError(f"Unsupported pkl format: {list(pkl_data.keys())}")

        self.valid_indices = self._find_valid()
        logger.info(
            f"OccConditionLoader: {len(self.valid_indices)} valid sequences "
            f"from {len(self.frames)} frames"
        )

    def _find_valid(self) -> list[int]:
        valid = []
        for i in range(len(self.frames) - self.sequence_length + 1):
            all_exist = True
            for j in range(self.sequence_length):
                token = self.frames[i + j]["token"]
                sem_path = os.path.join(self.occ_render_dir, token, "semantic.npz")
                if not os.path.exists(sem_path):
                    all_exist = False
                    break
            if all_exist:
                valid.append(i)
        return valid

    def __len__(self) -> int:
        return len(self.valid_indices)

    def _get_real_image_for_cam(
        self, token: str, cam_name: str,
    ) -> str | None:
        """通过 token + 相机名查找真实 NuScenes 图片路径。

        比 _key 方式更可靠：_key 可能指向任意相机，而这里明确指定目标相机。
        """
        cam_images = self.token_to_cam_images.get(token, {})
        rel_path = cam_images.get(cam_name)
        if rel_path is None:
            return None
        full_path = os.path.join(self.nuscenes_data_root, rel_path)
        if os.path.exists(full_path):
            return full_path
        return None

    def sample_for_diffusion(
        self,
        device: str = "cuda",
    ) -> tuple[torch.Tensor, torch.Tensor, list[list[np.ndarray]], np.ndarray,
               list[str | None]]:
        """采样一组序列的 OCC 条件（扩散模型输入格式）。

        Returns:
            (occ_semantic_seq, occ_depth_seq, semantic_argmax_per_frame,
             timestamps, real_image_paths)
            - occ_semantic_seq: (V, T, 3, H, W) 用于扩散模型
            - occ_depth_seq: (V, T, 3, H, W) 用于扩散模型
            - semantic_argmax_per_frame: T 个 list[ndarray]
            - timestamps: (T,) 归一化时间戳
            - real_image_paths: T 个路径（或 None），对应 cam_idx 相机的真实图片
        """
        if not self.valid_indices:
            raise RuntimeError("No valid OCC condition sequences found")

        start = random.choice(self.valid_indices)
        target_cam = CAM_NAMES[self.cam_idx]

        all_sem_cams = []
        all_dep_cams = []
        all_sem_argmax = []
        real_paths: list[str | None] = []

        for j in range(self.sequence_length):
            frame = self.frames[start + j]
            token = frame["token"]
            sem_cams, dep_cams, sem_argmax_list = load_occ_conditions_for_frame(
                self.occ_render_dir, token, self.num_cameras,
                self.target_h, self.target_w,
            )
            all_sem_cams.append(sem_cams)
            all_dep_cams.append(dep_cams)
            all_sem_argmax.append(sem_argmax_list)
            real_paths.append(self._get_real_image_for_cam(token, target_cam))

        occ_semantic_seq = torch.stack(all_sem_cams, dim=1).to(device)
        occ_depth_seq = torch.stack(all_dep_cams, dim=1).to(device)

        indices = np.arange(self.sequence_length)
        timestamps = indices / max(indices[-1], 1) * (self.sequence_length / 4)

        return (occ_semantic_seq, occ_depth_seq, all_sem_argmax,
                timestamps, real_paths)


# =====================================================================
# §6  DGGT 训练步（完全对齐 dggt/train.py 第 102-252 行）
# =====================================================================


def compute_lifespan_loss(gamma: torch.Tensor) -> torch.Tensor:
    return torch.mean(torch.abs(1 / (gamma + 1e-6)))


def alpha_t(
    t: torch.Tensor,
    t0: torch.Tensor,
    alpha: torch.Tensor,
    gamma0: torch.Tensor = 1,
    gamma1: float = 0.1,
) -> torch.Tensor:
    sigma = torch.log(torch.tensor(gamma1)).to(gamma0.device) / ((gamma0) ** 2 + 1e-6)
    conf = torch.exp(sigma * (t0 - t) ** 2)
    alpha_ = alpha * conf
    return alpha_.float()


def dggt_train_step(
    model: DDP,
    batch: dict,
    lpips_loss_fn: lpips.LPIPS,
    binary_loss_fn: torch.nn.BCEWithLogitsLoss,
    device: torch.device,
    step: int,
    dtype: torch.dtype = torch.float32,
    real_gt_weight: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float], torch.Tensor, torch.Tensor, torch.Tensor]:
    """DGGT 单步训练，与 dggt/train.py 完全一致。

    当 batch 中包含 "gt_images" 且 real_gt_weight > 0 时，额外计算
    渲染结果与真实 NuScenes 图片之间的 L1 + LPIPS 混合 loss。
    """
    dggt_dir = os.path.join(os.path.dirname(__file__), "dggt")
    if dggt_dir not in sys.path:
        sys.path.insert(0, dggt_dir)

    from dggt.utils.pose_enc import pose_encoding_to_extri_intri
    from dggt.utils.geometry import unproject_depth_map_to_point_map
    from dggt.utils.gs import concat_list, get_split_gs
    from gsplat.rendering import rasterization

    images = batch["images"].to(device)
    sky_mask = batch["masks"].to(device).permute(0, 1, 3, 4, 2)
    bg_mask = (sky_mask == 0).any(dim=-1)
    timestamps = batch["timestamps"][0].to(device)

    has_dynamic = "dynamic_mask" in batch
    if has_dynamic:
        dynamic_masks = batch["dynamic_mask"].to(device)[:, :, 0, :, :]

    with torch.cuda.amp.autocast(dtype=dtype):
        predictions = model(images)
        H, W = images.shape[-2:]
        extrinsics, intrinsics = pose_encoding_to_extri_intri(
            predictions["pose_enc"], (H, W),
        )
        extrinsic = extrinsics[0]
        bottom = (
            torch.tensor([0.0, 0.0, 0.0, 1.0], device=extrinsic.device)
            .view(1, 1, 4)
            .expand(extrinsic.shape[0], 1, 4)
        )
        extrinsic = torch.cat([extrinsic, bottom], dim=1)
        intrinsic = intrinsics[0]

        depth_map = predictions["depth"][0]
        point_map = unproject_depth_map_to_point_map(
            depth_map, extrinsics[0], intrinsics[0],
        )[None, ...]
        point_map = torch.from_numpy(point_map).to(device).float()

        gs_map = predictions["gs_map"]
        gs_conf = predictions["gs_conf"]
        dy_map = predictions["dynamic_conf"].squeeze(-1)
        semantic_logits = predictions["semantic_logits"]

        static_mask = torch.ones_like(bg_mask)
        static_points = point_map[static_mask].reshape(-1, 3)
        gs_dynamic_list = dy_map[static_mask].sigmoid()
        static_rgbs, static_opacity, static_scales, static_rotations = get_split_gs(
            gs_map, static_mask,
        )
        static_opacity = static_opacity * (1 - gs_dynamic_list)
        static_gs_conf = gs_conf[static_mask]
        frame_idx = torch.nonzero(static_mask, as_tuple=False)[:, 1]
        gs_timestamps = timestamps[frame_idx]

        dynamic_points, dynamic_rgbs = [], []
        dynamic_opacitys, dynamic_scales, dynamic_rotations = [], [], []
        for i in range(dy_map.shape[1]):
            point_map_i = point_map[:, i]
            bg_mask_i = bg_mask[:, i]
            dynamic_point = point_map_i[bg_mask_i].reshape(-1, 3)
            d_rgb, d_opa, d_scl, d_rot = get_split_gs(gs_map[:, i], bg_mask_i)
            gs_dynamic_list_i = dy_map[:, i][bg_mask_i].sigmoid()
            d_opa = d_opa * gs_dynamic_list_i
            dynamic_points.append(dynamic_point)
            dynamic_rgbs.append(d_rgb)
            dynamic_opacitys.append(d_opa)
            dynamic_scales.append(d_scl)
            dynamic_rotations.append(d_rot)

        chunked_renders, chunked_alphas = [], []
        S = extrinsic.shape[0]
        for idx in range(S):
            t0 = timestamps[idx]
            static_opacity_ = alpha_t(
                gs_timestamps, t0, static_opacity, gamma0=static_gs_conf,
            )
            static_gs_list = [
                static_points, static_rgbs, static_opacity_,
                static_scales, static_rotations,
            ]
            if dynamic_points:
                world_points, rgbs, opacity, scales, rotation = concat_list(
                    static_gs_list,
                    [
                        dynamic_points[idx], dynamic_rgbs[idx],
                        dynamic_opacitys[idx], dynamic_scales[idx],
                        dynamic_rotations[idx],
                    ],
                )
            else:
                world_points, rgbs, opacity, scales, rotation = static_gs_list

            renders_chunk, alphas_chunk, _ = rasterization(
                means=world_points,
                quats=rotation,
                scales=scales,
                opacities=opacity,
                colors=rgbs,
                viewmats=extrinsic[idx][None],
                Ks=intrinsic[idx][None],
                width=W,
                height=H,
            )
            chunked_renders.append(renders_chunk)
            chunked_alphas.append(alphas_chunk)

        renders = torch.cat(chunked_renders, dim=0)
        alphas = torch.cat(chunked_alphas, dim=0)
        bg_render = model.module.sky_model(images, extrinsic, intrinsic)
        renders = alphas * renders + (1 - alphas) * bg_render

        rendered_image = renders.permute(0, 3, 1, 2)
        target_image = images[0]

        # ==================== Loss（与 dggt/train.py 完全一致）====================

        loss = F.l1_loss(rendered_image, target_image)

        sky_mask_loss = F.l1_loss(alphas, 1 - sky_mask[0, ..., 0][..., None])
        loss += sky_mask_loss

        gs_conf_loss = compute_lifespan_loss(static_gs_conf)
        loss += 0.01 * gs_conf_loss

        if has_dynamic:
            dynamic_loss = binary_loss_fn(dy_map[0], dynamic_masks[0].float())
            loss = loss + 0.05 * dynamic_loss
        else:
            dynamic_loss = torch.tensor(0.0, device=device)

        if step >= 0:
            lpips_val = lpips_loss_fn(rendered_image, target_image)
            loss += 0.05 * min(step / 1000, 1.0) * lpips_val.mean()

        gt_loss_val = 0.0
        if real_gt_weight > 0 and "gt_images" in batch:
            gt_images = batch["gt_images"][0].to(device)
            gt_l1 = F.l1_loss(rendered_image, gt_images)
            gt_lpips = lpips_loss_fn(rendered_image, gt_images).mean()
            gt_combined = gt_l1 + 0.05 * gt_lpips
            loss = loss + real_gt_weight * gt_combined
            gt_loss_val = gt_combined.item()

    log_dict = {
        "total": loss.item(),
        "sky": sky_mask_loss.item(),
        "lifespan": gs_conf_loss.item(),
        "dynamic": dynamic_loss.item() if isinstance(dynamic_loss, torch.Tensor) else 0.0,
        "gt_loss": gt_loss_val,
    }
    return loss, log_dict, rendered_image, target_image, dy_map


# =====================================================================
# §7  Phase 2: 联合训练——用 DGGT 渲染结果反向微调扩散模型
# =====================================================================


def diffusion_denoise_step(
    diffusion_model: torch.nn.Module,
    rendered_images: torch.Tensor,
    occ_semantic_seq: torch.Tensor,
    occ_depth_seq: torch.Tensor,
    num_frames: int,
    num_cameras: int,
    device: str = "cuda",
) -> torch.Tensor:
    """对 DGGT 渲染结果做单步 denoising loss，梯度可以回传到扩散模型。

    原理（来自 StandardDiffusionLoss._forward）：
        1. 将 rendered_images encode 到 latent 空间作为 "clean target"
        2. 对 latent 加随机噪声 → noised_input
        3. 让扩散模型预测去噪结果
        4. loss = MSE(prediction, clean_target)

    这样 loss 可以同时回传给：
        - 扩散模型的 VideoUNet（预测质量）
        - 扩散模型的 ControlNet encoder（条件编码质量）

    Args:
        diffusion_model: DiffusionEngine，已设为 train()。
        rendered_images: (V*T, 3, H, W) DGGT 渲染结果，[0,1]。
        occ_semantic_seq: (V, T, 3, H, W) OCC 语义条件。
        occ_depth_seq: (V, T, 3, H, W) OCC 深度条件。

    Returns:
        denoising_loss: scalar tensor（可反传）。
    """
    from sample_utils import init_embedder_options

    images_for_encode = rendered_images * 2.0 - 1.0

    with torch.no_grad():
        z_clean = diffusion_model.encode_first_stage(images_for_encode)

    unique_keys = set([x.input_key for x in diffusion_model.conditioner.embedders])
    value_dict = init_embedder_options(unique_keys)
    value_dict["cond_aug"] = 0.0

    cond_img = rearrange(
        images_for_encode, "(v t) c h w -> v t c h w", v=num_cameras, t=num_frames,
    )[:, 0:1, ...]
    value_dict["cond_frames_without_noise"] = cond_img
    value_dict["cond_frames"] = cond_img
    value_dict["occ_semantic"] = occ_semantic_seq[:, :num_frames, ...]
    value_dict["occ_depth"] = occ_depth_seq[:, :num_frames, ...]

    batch_keys = list(set([x.input_key for x in diffusion_model.conditioner.embedders]))
    batch_dict = diffusion_model.get_batch_adj(
        keys=batch_keys, value_dict=value_dict, N=[num_frames],
    )

    cond = diffusion_model.conditioner(batch_dict)

    sigma_sampler = diffusion_model.loss_fn.sigma_sampler
    sigmas = sigma_sampler(z_clean.shape[0]).to(z_clean.device)

    cond_mask = torch.zeros_like(sigmas)
    noise = torch.randn_like(z_clean)

    from vwm.util import append_dims
    sigmas_bc = append_dims(sigmas, z_clean.ndim)
    noised_input = z_clean + noise * sigmas_bc

    model_output = diffusion_model.denoiser(
        diffusion_model.model, noised_input, sigmas, cond, cond_mask,
    )

    w = append_dims(diffusion_model.loss_fn.loss_weighting(sigmas), z_clean.ndim)
    loss = torch.mean(
        (w * (model_output - z_clean) ** 2).reshape(z_clean.shape[0], -1), dim=1,
    ).mean()

    return loss


def _save_diffusion_ckpt(
    diffusion_model: torch.nn.Module,
    log_dir: str,
    tag: str,
) -> None:
    """保存扩散模型的两种权重格式。

    1. 增量权重（仅 requires_grad=True 的参数）：体积小，用于恢复 Phase 2 训练。
    2. 完整权重（所有参数）：可直接用于推理，无需再合并基础权重。
    """
    ckpt_dir = os.path.join(log_dir, "ckpt")

    trainable_state = {
        n: p.cpu().clone()
        for n, p in diffusion_model.named_parameters()
        if p.requires_grad
    }
    torch.save(
        trainable_state,
        os.path.join(ckpt_dir, f"diffusion_finetuned_{tag}.pt"),
    )

    full_state = {
        n: p.cpu().clone()
        for n, p in diffusion_model.named_parameters()
    }
    torch.save(
        full_state,
        os.path.join(ckpt_dir, f"diffusion_full_{tag}.pt"),
    )


# =====================================================================
# §8  主训练循环
# =====================================================================


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Online cascade: Diffusion + DGGT")
    parser.add_argument("--occ_render_dir", type=str, required=True)
    parser.add_argument("--pkl_path", type=str, required=True)
    parser.add_argument("--diffusion_config", type=str, default="configs/example/nusc_mv.yaml")
    parser.add_argument("--diffusion_ckpt", type=str, default="ckpt/Video/video_pretrained.safetensors")
    parser.add_argument("--diffusion_finetuned_ckpt", type=str, default=None,
                        help="Phase 2 微调后的扩散模型增量权重路径，恢复训练时使用")
    parser.add_argument("--dggt_ckpt", type=str, required=True)
    parser.add_argument("--log_dir", type=str, default="./logs/cascade")
    parser.add_argument("--max_epoch", type=int, default=50000)
    parser.add_argument("--sequence_length", type=int, default=4)
    parser.add_argument("--save_image", type=int, default=100)
    parser.add_argument("--save_ckpt", type=int, default=100)
    parser.add_argument("--local_rank", type=int, default=0)
    parser.add_argument("--cam_idx", type=int, default=0)
    parser.add_argument("--num_cameras", type=int, default=6)
    parser.add_argument("--height", type=int, default=256, help="扩散模型条件高度")
    parser.add_argument("--width", type=int, default=512, help="扩散模型条件宽度")
    parser.add_argument("--num_frames", type=int, default=8, help="扩散模型每轮帧数")
    parser.add_argument("--cfg_scale", type=float, default=2.5)
    parser.add_argument("--n_steps", type=int, default=50, help="扩散采样步数")
    parser.add_argument("--skip_diffusion", action="store_true",
                        help="跳过扩散推理，用随机 RGB 测试 DGGT 训练循环")
    parser.add_argument("--phase2_start", type=int, default=-1,
                        help="Phase 2 开始步数（解冻扩散模型联合训练）。-1 = 不启用")
    parser.add_argument("--phase2_diffusion_lr", type=float, default=1e-6,
                        help="Phase 2 扩散模型学习率")
    parser.add_argument("--phase2_unfreeze_unet_temporal", action="store_true",
                        help="Phase 2 是否解冻 VideoUNet 的 time_stack 层")
    parser.add_argument("--use_real_gt", action="store_true",
                        help="启用真实 NuScenes 图片作为额外 GT（混合 loss）")
    parser.add_argument("--real_gt_weight", type=float, default=0.3,
                        help="真实 GT loss 的权重（0~1，推荐 0.2~0.5）")
    parser.add_argument("--nuscenes_data_root", type=str, default="./data/nuscenes/",
                        help="NuScenes 数据集根目录")
    return parser.parse_args()


def _unfreeze_diffusion_for_phase2(
    diffusion_model: torch.nn.Module,
    lr: float,
    unfreeze_temporal: bool,
) -> tuple[list[str], AdamW]:
    """Phase 2 初始化：解冻扩散模型的可训练部分并创建优化器。

    策略：
        - 总是解冻 ControlNet encoder（Controlnetencoder_semantic / _depth）
        - 可选解冻 VideoUNet 的 temporal（time_stack）层
        - VAE / denoiser scaling 始终冻结

    Returns:
        (unfrozen_names, diffusion_optimizer)
    """
    unfrozen_names: list[str] = []

    for embedder in diffusion_model.conditioner.embedders:
        if getattr(embedder, "is_trainable", False):
            for n, p in embedder.named_parameters():
                p.requires_grad = True
                unfrozen_names.append(f"conditioner.{n}")

    if unfreeze_temporal:
        for n, p in diffusion_model.model.named_parameters():
            if "time_stack" in n or "temporal" in n:
                p.requires_grad = True
                unfrozen_names.append(f"model.{n}")

    trainable_params = [p for p in diffusion_model.parameters() if p.requires_grad]
    diffusion_optimizer = AdamW(trainable_params, lr=lr, weight_decay=1e-5)

    return unfrozen_names, diffusion_optimizer


def main(args: argparse.Namespace) -> None:
    dist.init_process_group(backend="nccl")
    args.local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(args.local_rank)
    device = torch.device("cuda", args.local_rank)
    dtype = torch.float32

    if args.local_rank == 0:
        os.makedirs(args.log_dir, exist_ok=True)
        os.makedirs(os.path.join(args.log_dir, "images"), exist_ok=True)
        os.makedirs(os.path.join(args.log_dir, "ckpt"), exist_ok=True)

    # ---- 1. OCC 条件数据源 ----
    logger.info("Loading OCC condition index...")
    occ_loader = OccConditionLoader(
        occ_render_dir=args.occ_render_dir,
        pkl_path=args.pkl_path,
        cam_idx=args.cam_idx,
        sequence_length=args.sequence_length,
        num_cameras=args.num_cameras,
        target_h=args.height,
        target_w=args.width,
        nuscenes_data_root=args.nuscenes_data_root,
    )

    # ---- 2. 扩散模型（Phase 1 冻结） ----
    diffusion_model = None
    if not args.skip_diffusion:
        logger.info("Loading diffusion model (frozen for Phase 1)...")
        diffusion_model = load_diffusion_model(
            args.diffusion_config,
            args.diffusion_ckpt,
            device=str(device),
            finetuned_ckpt=args.diffusion_finetuned_ckpt,
        )

    # ---- 3. DGGT 模型（与 dggt/train.py 完全一致） ----
    logger.info("Loading DGGT model...")
    dggt_dir = os.path.join(os.path.dirname(__file__), "dggt")
    if dggt_dir not in sys.path:
        sys.path.insert(0, dggt_dir)
    from dggt.models.vggt import VGGT

    model = VGGT().to(device)
    checkpoint = torch.load(args.dggt_ckpt, map_location="cpu")
    model.load_state_dict(checkpoint, strict=False)

    model.train()
    model = DDP(model, device_ids=[args.local_rank])
    model._set_static_graph()

    lpips_loss_fn = lpips.LPIPS(net="alex").to(device)
    binary_loss_fn = torch.nn.BCEWithLogitsLoss(reduction="mean")

    for param in model.module.parameters():
        param.requires_grad = False
    for head_name in ["gs_head", "instance_head", "sky_model"]:
        for param in getattr(model.module, head_name).parameters():
            param.requires_grad = True

    dggt_optimizer = AdamW([
        {"params": model.module.gs_head.parameters(), "lr": 4e-5},
        {"params": model.module.instance_head.parameters(), "lr": 4e-5},
        {"params": model.module.sky_model.parameters(), "lr": 1e-4},
    ], weight_decay=1e-4)

    warmup_iterations = 1000
    dggt_scheduler = LambdaLR(
        dggt_optimizer,
        lr_lambda=lambda step: min((step + 1) / warmup_iterations, 1.0) * 0.5 * (
            1 + torch.cos(torch.tensor(torch.pi * step / args.max_epoch))
        ),
    )

    # Phase 2 状态
    phase2_active = False
    diffusion_optimizer: AdamW | None = None
    phase2_enabled = (
        args.phase2_start >= 0
        and diffusion_model is not None
        and not args.skip_diffusion
    )

    # ---- 4. 训练循环 ----
    logger.info(
        f"Starting online cascade training: {args.max_epoch} steps, "
        f"{len(occ_loader)} valid sequences"
    )
    if phase2_enabled:
        logger.info(
            f"Phase 2 (joint fine-tune) will activate at step {args.phase2_start}, "
            f"diffusion LR={args.phase2_diffusion_lr}, "
            f"unfreeze_temporal={args.phase2_unfreeze_unet_temporal}"
        )
    if args.use_real_gt:
        logger.info(
            f"Real GT loss enabled: weight={args.real_gt_weight}, "
            f"nuscenes_root={args.nuscenes_data_root}"
        )

    for step in tqdm(range(args.max_epoch), disable=(args.local_rank != 0)):

        # ---- Phase 切换 ----
        if phase2_enabled and not phase2_active and step >= args.phase2_start:
            logger.info(
                f"=== PHASE 2 activated at step {step} ==="
            )
            phase2_active = True

            if args.local_rank == 0:
                p1_ckpt = os.path.join(
                    args.log_dir, "ckpt", "model_phase1_final.pt",
                )
                torch.save(model.module.state_dict(), p1_ckpt)
                logger.info(f"Phase 1 DGGT checkpoint saved: {p1_ckpt}")

            unfrozen_names, diffusion_optimizer = _unfreeze_diffusion_for_phase2(
                diffusion_model,
                lr=args.phase2_diffusion_lr,
                unfreeze_temporal=args.phase2_unfreeze_unet_temporal,
            )
            logger.info(
                f"Unfroze {len(unfrozen_names)} diffusion params. "
                f"Examples: {unfrozen_names[:5]}"
            )

        # ---- 4a. 采样 OCC 条件（扩散模型输入格式） ----
        occ_sem, occ_dep, sem_argmax_per_frame, timestamps, real_paths = (
            occ_loader.sample_for_diffusion(device=str(device))
        )

        # ---- 4b. 扩散生成 RGB ----
        if diffusion_model is not None and not args.skip_diffusion:
            cond_images = torch.zeros(
                args.num_cameras, args.num_frames, 3, args.height, args.width,
                device=device,
            )

            if not phase2_active:
                diffusion_model.to(device)

            rgb_all = diffusion_generate_rgb(
                model=diffusion_model,
                occ_semantic_seq=occ_sem,
                occ_depth_seq=occ_dep,
                cond_images=cond_images,
                num_frames=args.num_frames,
                num_cameras=args.num_cameras,
                device=str(device),
                cfg_scale=args.cfg_scale,
                n_steps=args.n_steps,
            )

            if not phase2_active:
                diffusion_model.cpu()
                torch.cuda.empty_cache()

            rgb_single_cam = rearrange(
                rgb_all, "(v t) c h w -> v t c h w",
                v=args.num_cameras, t=args.num_frames,
            )
            rgb_frames = rgb_single_cam[args.cam_idx, :args.sequence_length]
        else:
            rgb_frames = (
                torch.rand(
                    args.sequence_length, 3, args.height, args.width,
                    device=device,
                ) * 0.5 + 0.25
            )

        # ---- 4c. 加载真实 GT 图片（可选） ----
        gt_real_images: torch.Tensor | None = None
        if args.use_real_gt:
            gt_frames = []
            for p in real_paths:
                if p is not None:
                    gt_frames.append(
                        load_real_image(p, args.height, args.width),
                    )
                else:
                    gt_frames.append(
                        torch.zeros(3, args.height, args.width),
                    )
            gt_real_images = torch.stack(gt_frames).to(device)

        # ---- 4d. 构造 DGGT batch（在内存中，不落盘） ----
        batch = build_dggt_batch(
            rgb_frames=rgb_frames,
            semantic_argmax_per_frame=sem_argmax_per_frame,
            timestamps=timestamps,
            cam_idx=args.cam_idx,
            device=device,
            gt_real_images=gt_real_images,
        )

        # ---- 4e. DGGT 训练步（与 dggt/train.py 完全一致） ----
        dggt_optimizer.zero_grad()

        loss, log_dict, rendered_image, target_image, dy_map = dggt_train_step(
            model=model,
            batch=batch,
            lpips_loss_fn=lpips_loss_fn,
            binary_loss_fn=binary_loss_fn,
            device=device,
            step=step,
            dtype=dtype,
            real_gt_weight=args.real_gt_weight if args.use_real_gt else 0.0,
        )

        loss.backward()
        dggt_optimizer.step()
        dggt_scheduler.step()

        # ---- 4f. [Phase 2] 扩散模型微调步 ----
        diffusion_loss_val = 0.0
        if phase2_active and diffusion_optimizer is not None:
            diffusion_model.to(device)
            diffusion_model.train()

            diffusion_optimizer.zero_grad()

            rendered_for_diffusion = resize_and_crop_to_dggt(
                rendered_image.detach(),
            )
            vt = args.num_cameras * args.num_frames
            rendered_expanded = rendered_for_diffusion[:vt]
            if rendered_expanded.shape[0] < vt:
                rendered_expanded = rendered_expanded.repeat(
                    math.ceil(vt / rendered_expanded.shape[0]), 1, 1, 1,
                )[:vt]

            rendered_resized = F.interpolate(
                rendered_expanded,
                size=(args.height, args.width),
                mode="bilinear",
                align_corners=False,
            )

            diff_loss = diffusion_denoise_step(
                diffusion_model=diffusion_model,
                rendered_images=rendered_resized.to(device),
                occ_semantic_seq=occ_sem,
                occ_depth_seq=occ_dep,
                num_frames=args.num_frames,
                num_cameras=args.num_cameras,
                device=str(device),
            )

            diff_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in diffusion_model.parameters() if p.requires_grad],
                max_norm=1.0,
            )
            diffusion_optimizer.step()
            diffusion_loss_val = diff_loss.item()

            diffusion_model.eval()

        # ---- 4g. 日志 ----
        if args.local_rank == 0 and step % 1 == 0:
            phase_tag = "P2" if phase2_active else "P1"
            extra = ""
            if phase2_active:
                extra += f" | diff_loss: {diffusion_loss_val:.4f}"
            if args.use_real_gt:
                extra += f" | gt_loss: {log_dict['gt_loss']:.4f}"
            logger.info(
                f"[{phase_tag}][{step}/{args.max_epoch}] "
                f"Loss: {log_dict['total']:.4f} "
                f"| sky: {log_dict['sky']:.4f}"
                f"{extra} "
                f"| LR: {dggt_scheduler.get_last_lr()}"
            )

        # ---- 4h. 保存图像 ----
        if args.local_rank == 0 and step % args.save_image == 0:
            random_frame_idx = random.randint(0, rendered_image.shape[0] - 1)

            rendered = rendered_image[random_frame_idx].detach().cpu().clamp(0, 1)
            target = target_image[random_frame_idx].detach().cpu().clamp(0, 1)

            dy_map_sigmoid = torch.sigmoid(dy_map[0, random_frame_idx]).detach().cpu()
            dy_map_rgb = dy_map_sigmoid.unsqueeze(0).repeat(3, 1, 1)

            panels = [target, rendered, dy_map_rgb]

            if "gt_images" in batch:
                gt_img = batch["gt_images"][0, random_frame_idx].detach().cpu().clamp(0, 1)
                panels.append(gt_img)

            combined = torch.cat(panels, dim=-1)
            T.ToPILImage()(combined).save(
                os.path.join(
                    args.log_dir, "images",
                    f"step_{step}_frame_{random_frame_idx}.png",
                ),
            )

        # ---- 4i. 保存 checkpoint ----
        if args.local_rank == 0 and step > 0 and step % args.save_ckpt == 0:
            ckpt_path = os.path.join(args.log_dir, "ckpt", "model_latest.pt")
            torch.save(model.module.state_dict(), ckpt_path)

            if phase2_active and diffusion_model is not None:
                _save_diffusion_ckpt(diffusion_model, args.log_dir, "latest")
                logger.info(
                    f"[Checkpoint] Saved DGGT + diffusion at step {step}"
                )
            else:
                logger.info(f"[Checkpoint] Saved DGGT at step {step}")

    # ---- 最终保存 ----
    if args.local_rank == 0:
        torch.save(
            model.module.state_dict(),
            os.path.join(args.log_dir, "ckpt", "model_final.pt"),
        )
        if phase2_active and diffusion_model is not None:
            _save_diffusion_ckpt(diffusion_model, args.log_dir, "final")
        logger.info("Training complete.")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = parse_args()
    main(args)
