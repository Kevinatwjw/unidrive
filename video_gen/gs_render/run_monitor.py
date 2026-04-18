"""
对比试验脚本：固定场景 + EMA 模型，跑一遍前向，存 GT/render/diff/depth、点云、全局地图。

与 train.py 的 Debug Hook 不同：Hook 用当前训练 batch、训练中模型做轻量 dump；本脚本
用于可重复的对照组评测，需指定 checkpoint、scene_name、start_idx、num_frames。
"""
from __future__ import annotations

import argparse
import logging
import os
from typing import Dict

import torch
from torchvision.utils import save_image

from dataset.dataset import GuassianDataset
from map.global_mapper import GlobalSceneAggregator
from model_wrapper import Stage1ModelWrapper
from metrics import MetricComputer


def _move_to_device(batch: Dict, device: torch.device) -> Dict:
    out = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device, non_blocking=True)
        else:
            out[k] = v
    return out


def _slice_frame_outputs(outputs: Dict[str, torch.Tensor], frame_idx: int) -> Dict[str, torch.Tensor]:
    sliced = {}
    for key, value in outputs.items():
        if isinstance(value, torch.Tensor) and value.dim() >= 1:
            sliced[key] = value[frame_idx : frame_idx + 1]
        else:
            sliced[key] = value
    return sliced


def _parse_args():
    p = argparse.ArgumentParser(description="Monitor: 固定场景 + EMA，GT/render/diff/depth、点云、全局地图")
    p.add_argument("--data_root", type=str, required=True)
    p.add_argument("--info_pkl", type=str, required=True)
    p.add_argument("--render_output_path", type=str, required=True)
    p.add_argument("--checkpoint", type=str, required=True, help="完整断点 checkpoint_step_xxx.pt，用 EMA 推理")
    p.add_argument("--scene_name", type=str, required=True, help="如 scene-0001")
    p.add_argument("--start_idx", type=int, default=0)
    p.add_argument("--num_frames", type=int, default=4)
    p.add_argument("--out_dir", type=str, required=True, help="输出根目录，下建 {scene_name}/ 等")
    p.add_argument("--metrics", action="store_true", help="是否算 PSNR/SSIM/LPIPS")
    return p.parse_args()


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    logger = logging.getLogger(__name__)
    args = _parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = GuassianDataset(
        data_root=args.data_root,
        info_pkl=args.info_pkl,
        render_output_path=args.render_output_path,
        split="train",
        return_len=args.num_frames,
        sample_stride=1,
    )
    batch = dataset.get_sequence(args.scene_name, args.start_idx, args.num_frames)
    tokens = batch["token"]
    scene_name = batch["scene_name"]
    if len(tokens) < args.num_frames:
        raise ValueError(f"Token count {len(tokens)} < num_frames {args.num_frames}")
    batch = _move_to_device(batch, device)

    model = Stage1ModelWrapper().to(device)
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    if "ema" in ckpt:
        model.load_state_dict(ckpt["ema"], strict=False)
    else:
        model.load_state_dict(ckpt["model"], strict=False)
    model.eval()

    monitor_inputs = {
        "semantic": batch["semantic"],
        "depth": batch["depth"],
        "intrinsics": batch["intrinsics"],
        "c2e": batch["c2e"],
        "e2c": batch["e2c"],
        "ego2global": batch["ego2global"],
        "token": batch.get("token"),
        "scene_name": scene_name,
    }
    if "weather" in batch:
        monitor_inputs["weather"] = batch["weather"]
    if "daytime" in batch:
        monitor_inputs["daytime"] = batch["daytime"]
    with torch.no_grad():
        monitor_outputs = model(monitor_inputs)

    step_dir = os.path.join(args.out_dir, scene_name)
    os.makedirs(step_dir, exist_ok=True)
    cams = dataset.cams
    mapper = GlobalSceneAggregator()
    pt_paths = []
    do_metrics = args.metrics
    metric_comp = MetricComputer(device=device) if do_metrics else None
    metrics_list = []

    for t in range(args.num_frames):
        token = tokens[t]
        frame_out_dir = os.path.join(step_dir, str(token))
        os.makedirs(frame_out_dir, exist_ok=True)
        frame_info = {"token": token, "scene_name": scene_name}
        frame_outputs = _slice_frame_outputs(monitor_outputs, t)
        gt = batch["gt_image"][t]
        pred = frame_outputs["render_images"][0]
        if do_metrics and metric_comp is not None:
            gt_m = gt.clamp(0, 1).unsqueeze(0).to(device=device, dtype=torch.float32)   # [1, V, 3, H, W]
            pred_m = pred.clamp(0, 1).unsqueeze(0).to(device=device, dtype=torch.float32)
            m = metric_comp(pred_m, gt_m, clamp=False)
            metrics_list.append({k: float(v) for k, v in m.items()})
        gt_png = gt.clamp(0, 1).detach().cpu()
        pred_png = pred.clamp(0, 1).detach().cpu()
        diff_png = (gt_png - pred_png).abs()
        for sub in ("gt", "render", "diff"):
            os.makedirs(os.path.join(frame_out_dir, sub), exist_ok=True)
        for v in range(gt_png.shape[0]):
            cam = cams[v]
            save_image(gt_png[v], os.path.join(frame_out_dir, "gt", f"{cam}.png"))
            save_image(pred_png[v], os.path.join(frame_out_dir, "render", f"{cam}.png"))
            save_image(diff_png[v], os.path.join(frame_out_dir, "diff", f"{cam}.png"))
        if "render_depths" in frame_outputs:
            os.makedirs(os.path.join(frame_out_dir, "depth"), exist_ok=True)
            depth = frame_outputs["render_depths"][0].detach().cpu()
            depth_vis = depth / (depth.max().clamp_min(1e-6))
            for v in range(depth_vis.shape[0]):
                save_image(depth_vis[v], os.path.join(frame_out_dir, "depth", f"{cams[v]}.png"))
        mapper.process_and_save(
            outputs=frame_outputs,
            ego2global=batch["ego2global"][t],
            frame_info=frame_info,
            output_root=frame_out_dir,
            save_full_ply=False,
            save_static_pt=True,
            scene_name=scene_name,
        )
        pt_paths.append(os.path.join(frame_out_dir, scene_name, token, "gaussian_static.pt"))

    mapper.load_and_aggregate(pt_paths)
    mapper.save_ply(os.path.join(step_dir, "global_map.ply"))
    logger.info("Saved monitor outputs to %s", step_dir)

    if do_metrics and metrics_list:
        keys = metrics_list[0].keys()
        avg = {k: sum(m[k] for m in metrics_list) / len(metrics_list) for k in keys}
        logger.info("PSNR=%.3f SSIM=%.4f LPIPS=%.4f", avg.get("psnr", float("nan")), avg.get("ssim", float("nan")), avg.get("lpips", float("nan")))


if __name__ == "__main__":
    main()
