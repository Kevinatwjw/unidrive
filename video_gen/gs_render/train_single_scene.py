import argparse
import datetime
import logging
import os
from copy import deepcopy
from typing import Any, Dict, List

import torch
import torch.distributed as dist
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from tqdm import tqdm

from dataset.dataset import GuassianDataset
from losses.multi_cam_loss import MultiCamLoss
from map import DifferentiableSceneAggregator
from model_wrapper import Stage1ModelWrapper
from train_utils import MetricComputer


def _set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _create_logger(log_dir: str) -> logging.Logger:
    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger("gs_render_overfit")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    fh = logging.FileHandler(os.path.join(log_dir, "log.txt"))
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def _move_to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device, non_blocking=True)
        else:
            out[k] = v
    return out


def _get_required_global_feat(
    frame_output: Dict[str, torch.Tensor], frame_idx: int, device: torch.device
) -> torch.Tensor:
    """获取必需的 global_feat，缺失时抛出异常而非静默使用零向量。"""
    global_feat = frame_output.get("global_feat", None)
    if global_feat is None:
        raise ValueError(
            f"Frame {frame_idx} missing 'global_feat'. "
            f"This indicates a bug in model_wrapper - global_feat should always be output."
        )
    return global_feat.float()


def _pad_sequence_outputs(outputs_list: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """Pad a list of per-frame outputs (len=T) into [T, max_N, ...]."""
    max_n = 0
    for out in outputs_list:
        xyz = out["xyz"][0]
        max_n = max(max_n, int(xyz.shape[0]))

    pad_values = {
        "xyz": 0.0,
        "rot": torch.tensor([1.0, 0.0, 0.0, 0.0]),
        "scale": 1e-4,
        "opacity": 0.0,
        "rgb_sh": 0.0,
        "sh": 0.0,
        "semantic": 0,
        "dynamic_mask": False,
        "lifespan": 10000.0,
        "valid_points_mask": False,
    }

    def pad_tensor(t: torch.Tensor, target: int, pad_value: Any) -> torch.Tensor:
        if t.shape[0] == target:
            return t
        pad_shape = (target - t.shape[0],) + t.shape[1:]
        pad = torch.zeros(pad_shape, device=t.device, dtype=t.dtype)
        if isinstance(pad_value, torch.Tensor):
            pad[:] = pad_value.to(device=t.device, dtype=t.dtype)
        else:
            pad[:] = pad_value
        return torch.cat([t, pad], dim=0)

    stacked: Dict[str, torch.Tensor] = {}
    for key, pad_value in pad_values.items():
        if key not in outputs_list[0]:
            continue
        padded = []
        for out in outputs_list:
            tensor = out[key][0]
            padded.append(pad_tensor(tensor, max_n, pad_value))
        stacked[key] = torch.stack(padded, dim=0)

    # 从 valid_points_mask 计算每帧的有效点数
    counts = []
    for out in outputs_list:
        if "valid_points_mask" in out:
            counts.append(int(out["valid_points_mask"][0].sum().item()))
        else:
            # Fallback: 如果没有 mask，假设所有点都有效
            counts.append(int(out["xyz"].shape[1]))
    stacked["valid_points_count"] = torch.tensor(counts, device=outputs_list[0]["xyz"].device)
    return stacked


@torch.no_grad()
def _update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float = 0.9999) -> None:
    for ema_p, p in zip(ema_model.parameters(), model.parameters()):
        ema_p.mul_(decay).add_(p.data, alpha=1.0 - decay)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", type=str, required=True)
    p.add_argument("--info_pkl", type=str, required=True)
    p.add_argument("--render_output_path", type=str, required=True)
    p.add_argument("--results_dir", type=str, default="logs/gs_render_overfit")

    p.add_argument("--scene_name", type=str, required=True)
    p.add_argument("--start_idx", type=int, default=0)
    p.add_argument("--num_frames", type=int, default=1)

    p.add_argument("--sample_stride", type=int, default=1)
    p.add_argument("--resize_h", type=int, default=512)
    p.add_argument("--resize_w", type=int, default=800)

    p.add_argument("--max_steps", type=int, default=500)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--warmup_steps", type=int, default=100)
    p.add_argument("--log_interval", type=int, default=10)

    p.add_argument("--lambda_lifespan", type=float, default=0.0)
    p.add_argument("--lambda_sky_alpha", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main(args: argparse.Namespace) -> None:
    if dist.is_available() and dist.is_initialized():
        raise RuntimeError("This script is single-GPU only; don't launch with DDP.")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    _set_seed(args.seed)

    ct_str = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_dir = os.path.join(args.results_dir, ct_str)
    logger = _create_logger(log_dir)
    logger.info("Device=%s", device)
    logger.info(
        "Overfit scene=%s start=%d T=%d stride=%d",
        args.scene_name,
        args.start_idx,
        args.num_frames,
        args.sample_stride,
    )

    dataset = GuassianDataset(
        data_root=args.data_root,
        info_pkl=args.info_pkl,
        render_output_path=args.render_output_path,
        split="train",
        resize=(args.resize_h, args.resize_w),
        return_len=args.num_frames,
        sample_stride=args.sample_stride,
        random_sample=False,
        times=1,
    )

    fixed = dataset.get_sequence(
        scene_name=args.scene_name,
        start_idx=args.start_idx,
        num_frames=args.num_frames,
    )
    # Add batch dimension B=1 for tensors: [T, ...] -> [1, T, ...]
    for k, v in list(fixed.items()):
        if isinstance(v, torch.Tensor) and k not in ("frame_indices",):
            fixed[k] = v.unsqueeze(0)

    model = Stage1ModelWrapper().to(device)
    model.train()

    ema_model = deepcopy(model).to(device)
    ema_model.eval()
    for p in ema_model.parameters():
        p.requires_grad = False

    loss_fn = MultiCamLoss({}, rank=0)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def lr_schedule(step: int) -> float:
        return min((step + 1) / max(args.warmup_steps, 1), 1.0)

    scheduler = LambdaLR(optimizer, lr_lambda=lr_schedule)
    aggregator = DifferentiableSceneAggregator()
    metric_comp = MetricComputer(device=device)

    pbar = tqdm(range(args.max_steps))
    for step in pbar:
        batch = _move_to_device(fixed, device)
        optimizer.zero_grad(set_to_none=True)

        B = int(batch["semantic"].shape[0])
        T = int(batch["semantic"].shape[1])
        assert B == 1, "This script assumes B=1."

        # 1) per-frame point prediction (T times)
        frame_outputs_batch = []
        for t in range(T):
            inputs_t = {
                "semantic": batch["semantic"][:, t],
                "depth": batch["depth"][:, t],
                "intrinsics": batch["intrinsics"][:, t],
                "c2e": batch["c2e"][:, t],
                "e2c": batch["e2c"][:, t],
                "ego2global": batch["ego2global"][:, t],
                "weather": batch.get("weather", None)[:, t] if "weather" in batch else None,
                "daytime": batch.get("daytime", None)[:, t] if "daytime" in batch else None,
            }
            inputs_t = {k: v for k, v in inputs_t.items() if v is not None}
            out_t = model(inputs_t, return_points_only=True)
            frame_outputs_batch.append(out_t)

        # 2) align/pad + aggregate
        frame_outputs = [{k: v[0:1] if isinstance(v, torch.Tensor) else v for k, v in out.items()} for out in frame_outputs_batch]
        aligned = _pad_sequence_outputs(frame_outputs)  # [T, max_N, ...]
        if "sh" not in aligned and "rgb_sh" in aligned:
            aligned["sh"] = aligned["rgb_sh"]

        ego2global = batch["ego2global"][0, :T]
        render_inputs = aggregator.aggregate_and_distribute(aligned, ego2global_batch=ego2global)

        # 3) render each frame via forward(render-only)
        images = []
        depths = []
        alphas = []
        for t in range(T):
            inputs_render = {
                "semantic": batch["semantic"][:, t],
                "depth": batch["depth"][:, t],
                "intrinsics": batch["intrinsics"][:, t],
                "c2e": batch["c2e"][:, t],
                "e2c": batch["e2c"][:, t],
                "ego2global": batch["ego2global"][:, t],
                "points_fg": render_inputs[t],
                "global_feat": _get_required_global_feat(frame_outputs_batch[t], t, device),
            }
            if "weather" in batch:
                inputs_render["weather"] = batch["weather"][:, t]
            if "daytime" in batch:
                inputs_render["daytime"] = batch["daytime"][:, t]
            render_out = model(inputs_render)
            images.append(render_out["render_images"][0])
            depths.append(render_out["render_depths"][0])
            alphas.append(render_out["render_alphas"][0])

        outputs = {
            "render_images": torch.stack(images, dim=0),
            "render_depths": torch.stack(depths, dim=0),
            "render_alphas": torch.stack(alphas, dim=0),
            "xyz": aligned["xyz"],
            "opacity": aligned["opacity"],
        }

        loss, loss_dict = loss_fn({"gt_image": batch["gt_image"][0]}, outputs, global_step=step)
        total_loss = loss

        # Optional sky alpha regularization
        if args.lambda_sky_alpha > 0:
            # simple mean penalty on alpha in far depth region (keep off by default)
            gt_depth = batch["depth"][0, :T]
            bg_mask = (gt_depth > 0.98).to(outputs["render_alphas"].dtype)
            sky_alpha_loss = (outputs["render_alphas"] * bg_mask).mean()
            total_loss = total_loss + args.lambda_sky_alpha * sky_alpha_loss
            loss_dict["loss/sky_alpha"] = float(sky_alpha_loss.item())

        total_loss.backward()
        optimizer.step()
        scheduler.step()
        _update_ema(ema_model, model, decay=0.9999)

        if step % args.log_interval == 0:
            with torch.no_grad():
                m = metric_comp(outputs["render_images"].unsqueeze(0), batch["gt_image"].detach(), clamp=True)
            msg = {
                "loss": float(total_loss.item()),
                "psnr": float(m.get("psnr", 0.0)),
                "ssim": float(m.get("ssim", 0.0)),
                "lpips": float(m.get("lpips", 0.0)),
                **{k.replace("loss/", ""): float(v) for k, v in loss_dict.items() if k.startswith("loss/")},
            }
            pbar.set_postfix({k: f"{v:.4f}" if isinstance(v, float) else v for k, v in msg.items()})
            logger.info("step=%d %s", step, msg)


if __name__ == "__main__":
    main(parse_args())

