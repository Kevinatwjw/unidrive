from __future__ import annotations

import os
import pickle
from argparse import ArgumentParser, Namespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from tqdm import tqdm

from depth_anything_3.api import DepthAnything3

# 6 个相机顺序：必须与 `render_eval_condition_gussian.py` / 训练读取顺序一致
CAMS: List[str] = [
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_FRONT_LEFT",
]


def _normalize_nuscenes_rel_path(rel_path: str) -> str:
    """将 pkl 里的 data_path 规范化为相对 data_root 的路径。"""
    if rel_path.startswith("./"):
        rel_path = rel_path[2:]
    # pkl 里可能带 ./data/nuscenes/samples/... 或 data/nuscenes/samples/...
    if "samples/" in rel_path:
        rel_path = rel_path.split("samples/")[-1]
        rel_path = os.path.join("samples", rel_path)
    rel_path = rel_path.lstrip("/")
    return rel_path


def _load_infos(info_pkl: str) -> List[Dict[str, Any]]:
    with open(info_pkl, "rb") as f:
        pkl_data = pickle.load(f)
    raw_infos = pkl_data["infos"]

    items_data: List[Dict[str, Any]] = []
    if isinstance(raw_infos, dict):
        for scene_name, frames in raw_infos.items():
            for frame in frames:
                frame["scene_name"] = scene_name
                items_data.append(frame)
    elif isinstance(raw_infos, list):
        items_data = raw_infos
        for frame in items_data:
            if "scene_name" not in frame:
                frame["scene_name"] = frame.get("scene_token", "unknown_scene")
    else:
        raise ValueError(f"Unsupported infos type: {type(raw_infos)}")

    return items_data


def _load_da3_model(
    device: torch.device,
    model_name: str,
    ckpt_path: str,
) -> DepthAnything3:
    """优先使用本地 safetensors 权重加载 DA3。"""
    # 关键：不要用 DepthAnything3.from_pretrained(...)，否则会触发 HF 自动下载权重。
    # 这里仅用 preset 构建网络结构，然后用本地 safetensors 灌入权重。
    model = DepthAnything3(model_name=model_name).to(device)

    if ckpt_path and os.path.exists(ckpt_path):
        try:
            from safetensors.torch import load_file  # type: ignore

            state_dict = load_file(ckpt_path, device=str(device))
            missing, unexpected = model.load_state_dict(state_dict, strict=False)
            if missing or unexpected:
                print(
                    "[DA3] Loaded safetensors with strict=False. "
                    f"missing={len(missing)} unexpected={len(unexpected)}"
                )
        except Exception as e:
            raise RuntimeError(
                f"Failed to load DA3 weights from safetensors: {ckpt_path}. "
                f"Error: {e}"
            ) from e
    else:
        raise FileNotFoundError(
            f"DA3 checkpoint not found: {ckpt_path}."
        )

    model.eval()
    return model


def _infer_da3_depth(
    model: DepthAnything3,
    image_paths: Sequence[str],
    process_res: int,
    process_res_method: str,
) -> np.ndarray:
    """对 6 张图推理，返回 [6,H,W] float32（原始输出分辨率）。"""
    with torch.no_grad():
        prediction = model.inference(
            list(image_paths),
            process_res=int(process_res),
            process_res_method=str(process_res_method),
        )
        depths = prediction.depth
        if isinstance(depths, torch.Tensor):
            depths = depths.detach().float().cpu().numpy()
        depths = np.asarray(depths)
    if depths.ndim != 3 or depths.shape[0] != 6:
        raise ValueError(f"Unexpected DA3 depth shape: {depths.shape} (expected [6,H,W])")
    return depths.astype(np.float32)


def _resize_depths(depths: np.ndarray, target_hw: Tuple[int, int]) -> np.ndarray:
    """将 [6,H,W] resize 到 [6,target_h,target_w]。"""
    target_h, target_w = target_hw
    resized: List[np.ndarray] = []
    for i in range(6):
        d = depths[i]
        d_resized = cv2.resize(
            d,
            (target_w, target_h),
            interpolation=cv2.INTER_LINEAR,
        )
        resized.append(d_resized)
    out = np.stack(resized, axis=0).astype(np.float32)
    if out.shape != (6, target_h, target_w):
        raise ValueError(f"Resize failed, got {out.shape}, expected {(6, target_h, target_w)}")
    return out


def _align_depth_range_for_project(depths: np.ndarray) -> np.ndarray:
    """
    将 DA3 的原始米制深度对齐到当前项目的深度约定:
      - 有效范围: [0, 40] 米
      - 远处 / 无穷远: 统一编码为 51.2 米
    这样写入的 da3_depth.npz 即可与 render_eval_condition_gussian.py
    生成的 depth_data.npz 在几何意义上对齐，便于后续 depth2pc / 训练复用。
    """
    if depths.dtype != np.float32:
        depths = depths.astype(np.float32)

    # 先做一个温和的裁剪，去掉明显异常的大值，避免数值不稳定
    depths = np.clip(depths, 0.0, 300.0)

    max_valid = 40.0   # 项目中认为的“有效最大深度”
    inf_depth = 51.2   # 项目中约定的“无穷远/天空”编码

    valid_mask = depths <= max_valid
    depths_aligned = np.where(valid_mask, depths, inf_depth).astype(np.float32)
    return depths_aligned


def main(args: Namespace) -> None:
    device = torch.device(args.device)
    model = _load_da3_model(
        device=device,
        model_name=args.model_name,
        ckpt_path=args.ckpt_path,
    )

    items_data = _load_infos(args.info_pkl)
    total_frames = len(items_data)
    print(f"[DA3] Total frames loaded: {total_frames}")

    # index_list: 允许只处理指定索引（方便并行/断点）
    if args.index_list is None:
        indices = list(range(total_frames))
    else:
        indices = list(args.index_list)

    err_log_path = os.path.join(args.output_root, "da3_error_list.txt")
    os.makedirs(args.output_root, exist_ok=True)

    for index in tqdm(indices, desc="DA3 depth inference", unit="frame", dynamic_ncols=True):
        item = items_data[index]
        token = item["token"]
        scene_name = item.get("scene_name", "unknown_scene")

        save_dir = os.path.join(args.output_root, scene_name, token)
        save_path = os.path.join(save_dir, "da3_depth.npz")
        if os.path.exists(save_path) and not args.overwrite:
            continue

        image_paths: List[str] = []
        for cam_name in CAMS:
            cam_info = item["cams"][cam_name]
            rel_path = cam_info.get("data_path", None)
            if rel_path is None:
                raise KeyError(f"Missing data_path for token={token}, cam={cam_name}")
            rel_path = _normalize_nuscenes_rel_path(rel_path)
            img_path = os.path.join(args.data_root, rel_path)
            if not os.path.exists(img_path):
                raise FileNotFoundError(f"Image not found: {img_path}")
            image_paths.append(img_path)

        try:
            depths = _infer_da3_depth(
                model,
                image_paths,
                process_res=args.process_res,
                process_res_method=args.process_res_method,
            )  # [6,h,w]
            depths = _resize_depths(depths, tuple(args.target_hw))  # [6, H, W]，与 render_eval_condition_gussian.py 一致

            # 对齐深度数值范围到项目约定的 [0,40] / 51.2m 编码，
            # 确保与 depth_data.npz 几何语义一致，方便 depth2pc / 训练直接复用。
            depths = _align_depth_range_for_project(depths)

            os.makedirs(save_dir, exist_ok=True)
            # 关键：用默认 key `arr_0`，与 dataset 里 np.load(...)[\"arr_0\"] 的读取习惯一致
            np.savez_compressed(save_path, depths)
        except Exception as e:
            with open(err_log_path, "a", encoding="utf-8") as f:
                f.write(f"{scene_name}\t{token}\tidx={index}\t{repr(e)}\n")


if __name__ == "__main__":
    parser = ArgumentParser(description="Generate DA3 depth maps for nuScenes frames.")
    parser.add_argument(
        "--data_root",
        type=str,
        required=True,
        help="nuScenes 数据根目录（包含 samples/）",
    )
    parser.add_argument(
        "--info_pkl",
        type=str,
        required=True,
        help="nuScenes infos pkl（与训练一致）",
    )
    parser.add_argument(
        "--ckpt_path",
        type=str,
        default="ckpt/da3/model.safetensors",
        help="DA3 safetensors 权重路径",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="da3nested-giant-large",
        help="DA3 preset 名称（仅用于构建网络结构；不会触发 HF 下载）",
    )
    parser.add_argument(
        "--output_root",
        type=str,
        default="video_gen/data/gt_depth",
        help="输出根目录：保存为 output_root/scene_name/token/da3_depth.npz",
    )
    parser.add_argument(
        "--target_hw",
        type=int,
        nargs=2,
        default=[512, 800],
        help="目标分辨率 H W（需与 render_eval_condition_gussian.py 输出一致）",
    )
    parser.add_argument(
        "--process_res",
        type=int,
        default=504,
        help=(
            "DA3 内部预处理分辨率上限（影响推理耗时/显存/细节）。"
            "例如 504（默认）、840、1008。"
        ),
    )
    parser.add_argument(
        "--process_res_method",
        type=str,
        default="upper_bound_resize",
        help="DA3 内部 resize 策略（传给 DepthAnything3.inference）。",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0" if torch.cuda.is_available() else "cpu",
        help="推理设备",
    )
    parser.add_argument("--overwrite", action="store_true", help="覆盖已存在文件")
    parser.add_argument("--index_list", type=int, nargs="+", default=None, help="只处理指定 frame 索引")

    main(parser.parse_args())

"""
python video_gen/gs_render/gaussian_model/gen_da3_depth.py \
  --data_root ./data/nuscenes \
  --info_pkl ./data/nuscenes_mini_infos_temporal_train_scene_v2.pkl \
  --ckpt_path ./ckpt/da3/model.safetensors \
  --output_root ./data/gt_depth \
  --target_hw 512 800 \
  --device cuda:0

python video_gen/gs_render/gaussian_model/gen_da3_depth.py \
  --data_root ./data/nuscenes \
  --info_pkl ./data/nuscenes_mini_infos_temporal_train_scene_v2.pkl \
  --ckpt_path ./ckpt/da3/model.safetensors \
  --model_name da3nested-giant-large \
  --output_root ./data/gt_depth \
  --target_hw 512 800 \
  --process_res 1008 \
  --process_res_method upper_bound_resize \
  --device cuda:0
"""