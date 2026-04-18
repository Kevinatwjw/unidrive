"""Training script for Occ3D-style Gaussian rendering."""
from __future__ import annotations
import argparse
import datetime
import logging
import os
import random
from copy import deepcopy
from typing import Dict, List
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, DistributedSampler
from tqdm import tqdm
from dataset.dataset import GuassianDataset
from losses.multi_cam_loss import MultiCamLoss
from map.global_mapper import DifferentiableSceneAggregator
from model_wrapper import Stage1ModelWrapper
from train_utils import (
    JsonlLogger,
    MetricComputer,
    RunLogger,
    TensorboardLogger,
    collect_step_stats,
    run_debug_hook,
)

def compute_lifespan_loss(gamma: torch.Tensor) -> torch.Tensor:
    """计算寿命正则损失：鼓励静态点具有更长的寿命。"""
    if gamma.numel() == 0:
        return torch.tensor(0.0, device=gamma.device, dtype=torch.float32)
    gamma = gamma.float()
    return torch.mean(torch.abs(1.0 / (gamma + 1e-6)))


def compute_sky_alpha_loss(
    render_alphas: torch.Tensor,
    gt_depth: torch.Tensor,
    threshold: float = 0.98,
) -> torch.Tensor:
    """计算天空 alpha 正则项：让前景在背景像素处透明。
    
    Args:
        render_alphas: [T, V, 1, H, W] 或 [B*T, V, 1, H, W]
        gt_depth: [T, V, 1, H, W] 或 [B*T, V, 1, H, W]，归一化到 [0, 1]
        threshold: 背景深度阈值，默认 0.98
    """
    bg_mask = (gt_depth > threshold).to(render_alphas.dtype)
    return (render_alphas * bg_mask).mean()


def compute_sky_alpha_loss_from_mask(
    render_alphas: torch.Tensor,
    sky_mask: torch.Tensor,
) -> torch.Tensor:
    """DGGT-style 强监督：使用 sky_mask 监督前景 alpha。
    
    Args:
        render_alphas: [T,V,1,H,W] (或同型)
        sky_mask: [T,V,H,W] 或 [T,V,1,H,W], 1=sky
    """
    if sky_mask.dim() == 5:
        sky = sky_mask.squeeze(2)
    else:
        sky = sky_mask
    sky = sky.to(render_alphas.device, dtype=render_alphas.dtype)
    # 强监督：天空区域 alpha=0，非天空区域 alpha=1
    target = 1.0 - sky.unsqueeze(2)  # [T,V,1,H,W], 天空区域=0，非天空区域=1
    return F.l1_loss(render_alphas, target)


def build_mv_filter_cfg(global_step: int, total_steps: int) -> Dict[str, object]:
    """分阶段启用多视角一致性过滤（训练用）。"""
    progress = global_step / max(total_steps - 1, 1)
    if progress < 0.10:
        return {"enabled": False, "eval_only": False}
    if progress < 0.40:
        return {
            "enabled": True,
            "eval_only": False,
            "K_vote": 2,
            "tau0": 0.12,
            "alpha": 0.015,
            "tau_behind": 0.20,
            "use_semantic": False,
        }
    return {
        "enabled": True,
        "eval_only": False,
        "K_vote": 3,
        "tau0": 0.08,
        "alpha": 0.01,
        "tau_behind": 0.10,
        "use_semantic": True,
    }


@torch.no_grad()
def update_ema(ema_model, model, decay=0.9999):
    """Step the EMA model towards the current model."""
    ema_params = dict(ema_model.named_parameters())
    model_params = dict(model.named_parameters())
    for name, param in model_params.items():
        if name in ema_params:
            ema_params[name].mul_(decay).add_(param.data, alpha=1 - decay)


def set_seed(seed: int) -> None:
    """Set random seed for reproducibility."""
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def create_logger(logging_dir: str, rank: int) -> logging.Logger:
    """Create a logger that writes to stdout and file."""
    logger = logging.getLogger(__name__)
    if rank == 0:
        os.makedirs(logging_dir, exist_ok=True)
        log_file = os.path.join(logging_dir, "log.txt")
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s - %(levelname)s - %(message)s",
            handlers=[logging.StreamHandler(), logging.FileHandler(log_file)],
        )
    else:
        logger.addHandler(logging.NullHandler())
    return logger


def move_to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    """Move tensor values in batch to the target device."""
    moved = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            moved[key] = value.to(device, non_blocking=True)
        else:
            moved[key] = value
    return moved


def compute_lifespan_loss_from_outputs(
    outputs: Dict[str, torch.Tensor],
    device: torch.device,
) -> torch.Tensor:
    """计算整个序列里所有 valid 且 static 的点的 lifespan 正则损失。
    
    Args:
        outputs: 包含 lifespan, valid_points_mask, dynamic_mask
        device: 目标设备
    """
    if "lifespan" not in outputs or outputs["lifespan"] is None:
        return torch.tensor(0.0, device=device)

    gamma = outputs["lifespan"]
    valid_mask = outputs.get("valid_points_mask", None)
    dyn_mask = outputs.get("dynamic_mask", None)

    if valid_mask is not None:
        assert valid_mask.dtype == torch.bool, f"valid_mask dtype: {valid_mask.dtype}"
    if dyn_mask is not None:
        assert dyn_mask.dtype == torch.bool, f"dynamic_mask dtype: {dyn_mask.dtype}"
    
    if valid_mask is not None and dyn_mask is not None:
        assert valid_mask.shape == dyn_mask.shape, (
            f"mask shape mismatch: valid={valid_mask.shape}, dyn={dyn_mask.shape}"
        )
        assert valid_mask.shape == gamma.shape[:2], (
            f"mask vs gamma shape: mask={valid_mask.shape}, gamma={gamma.shape[:2]}"
        )

    if valid_mask is None or dyn_mask is None:
        raise ValueError(
            f"compute_lifespan_loss_from_outputs requires both valid_points_mask and dynamic_mask. "
            f"Got valid_mask={valid_mask is not None}, dyn_mask={dyn_mask is not None}. "
            f"This indicates a bug in the training pipeline - masks should always be present."
        )
    
    static = valid_mask & (~dyn_mask)
    gamma = gamma[static].reshape(-1, 1) if gamma.dim() == 3 else gamma[static]
    return compute_lifespan_loss(gamma)


def pad_sequence_outputs(outputs_list):
    """将多帧点云输出填充到相同点数，便于时序聚合。
    
    Args:
        outputs_list: 每帧的点云输出列表，每帧形状为 [1, N_i, ...]
        
    Returns:
        stacked: 填充后的点云字典，所有属性形状为 [T, max_N, ...]
    """
    if not outputs_list:
        raise ValueError("outputs_list is empty.")
    max_n = max(out["xyz"].shape[1] for out in outputs_list)
    pad_values = {
        "xyz": 0.0,
        "rot": [1.0, 0.0, 0.0, 0.0],
        "scale": 1e-4,
        "opacity": 0.0,
        "rgb_sh": 0.0,
        "semantic": 0,
        "dynamic_mask": False,
        "lifespan": 10000.0,
        "valid_points_mask": False,
    }

    def pad_tensor(tensor, target_n, pad_value):
        """将点云张量填充到目标点数。"""
        if tensor.shape[0] == target_n:
            return tensor
        pad_shape = (target_n - tensor.shape[0],) + tensor.shape[1:]
        pad = torch.zeros(pad_shape, device=tensor.device, dtype=tensor.dtype)
        pad[:] = pad_value
        return torch.cat([tensor, pad], dim=0)

    stacked = {}
    for key, pad_value in pad_values.items():
        if key not in outputs_list[0]:
            continue
        padded = []
        for out in outputs_list:
            tensor = out[key][0]
            padded.append(pad_tensor(tensor, max_n, pad_value))
        stacked[key] = torch.stack(padded, dim=0)

    counts = []
    for i, out in enumerate(outputs_list):
        if "valid_points_mask" not in out:
            raise ValueError(
                f"Frame {i} missing 'valid_points_mask'. "
                f"This indicates a bug in model_wrapper - mask should always be output."
            )
        counts.append(int(out["valid_points_mask"][0].sum().item()))
    stacked["valid_points_count"] = torch.tensor(
        counts, device=outputs_list[0]["xyz"].device
    )
    stacked["max_N"] = max_n
    stacked["num_points_padded"] = max_n
    return stacked


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--info_pkl", type=str, required=True)
    parser.add_argument("--render_output_path", type=str, required=True)
    parser.add_argument("--results_dir", type=str, default="logs/gs_render")
    parser.add_argument("--num_frames", type=int, default=1, help="时序帧数 T（每个 batch 的时序长度，用于时序聚合）")
    parser.add_argument("--sample_stride", type=int, default=1, help="时间步长（控制时间稀疏采样，例如 stride=10 表示每隔 10 帧采样一次）")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--max_epoch", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--lambda_lifespan", type=float, default=0.01)
    parser.add_argument("--lambda_sky_alpha", type=float, default=0.01, help="天空 alpha 正则项权重")
    parser.add_argument("--save_ckpt_epoch", type=int, default=5, help="按 epoch 保存 checkpoint 的间隔")
    parser.add_argument("--log_interval", type=int, default=50)
    parser.add_argument("--warmup_steps", type=int, default=1000)
    parser.add_argument("--resume", action="store_true", help="是否从断点恢复训练")
    parser.add_argument("--resume_path", type=str, default=None, help="断点文件路径；未指定时默认从 ckpt/GS 下查找最新 checkpoint")
    parser.add_argument("--resume_strict", action="store_true", help="恢复时 load_state_dict 使用 strict=True")
    parser.add_argument(
        "--debug_hook_enable",
        action="store_true",
        help="启用 train-time debug hook",
    )
    parser.add_argument(
        "--debug_hook_interval",
        type=int,
        default=None,
        help="Debug hook 触发间隔（step）。默认与 log_interval 相同。",
    )
    parser.add_argument(
        "--debug_hook_dir",
        type=str,
        default=None,
        help="Debug 输出目录。默认 results_dir/<run>/debug。",
    )
    return parser.parse_args()


def main(args: argparse.Namespace) -> None:
    # 分布式/单卡初始化
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    ddp_enabled = world_size > 1

    rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    seed = 42
    set_seed(seed + rank)
    args.seed = seed

    if ddp_enabled:
        dist.init_process_group("nccl")

    # 日志与输出目录
    ct_str = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_dir = os.path.join(args.results_dir, ct_str)
    logger = create_logger(log_dir, rank)
    ckpt_root = os.path.join("ckpt", "GS")
    ckpt_dir = os.path.join(ckpt_root, ct_str)
    debug_hook_interval = args.debug_hook_interval if args.debug_hook_interval is not None else args.log_interval
    debug_hook_dir = args.debug_hook_dir or os.path.join(log_dir, "debug")
    if rank == 0:
        os.makedirs(ckpt_dir, exist_ok=True)
    if rank == 0 and args.debug_hook_enable:
        os.makedirs(debug_hook_dir, exist_ok=True)
        logger.info(
            "[DebugHook] enabled, interval=%d, out_dir=%s",
            debug_hook_interval,
            debug_hook_dir,
        )

    tb_logger = TensorboardLogger(log_dir=log_dir, enabled=(rank == 0))
    run_logger = RunLogger(logger=logger, rank=rank, log_dir=log_dir)
    jsonl_logger = JsonlLogger(
        path=os.path.join(log_dir, "metrics.jsonl"), 
        enabled=(rank == 0)
    )
    run_logger.log_once(args)

    # Data Loading
    dataset = GuassianDataset(
        data_root=args.data_root,
        info_pkl=args.info_pkl,
        render_output_path=args.render_output_path,
        split="train",
        return_len=args.num_frames,
        sample_stride=args.sample_stride,
        times=20,
    )
    if ddp_enabled:
        sampler = DistributedSampler(dataset, shuffle=True)
        dataloader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            sampler=sampler,
            num_workers=args.num_workers,
            pin_memory=True,
        )
    else:
        sampler = None
        dataloader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=True,
        )

    # Model / Loss / Optimizer / Scheduler
    model = Stage1ModelWrapper().to(device)
    if ddp_enabled:
        model = DDP(model, device_ids=[rank], find_unused_parameters=True)
    model.train()

    loss_cfg = {}
    loss_fn = MultiCamLoss(loss_cfg, rank)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def lr_schedule(step: int) -> float:
        warmup = min((step + 1) / max(args.warmup_steps, 1), 1.0)
        return warmup

    scheduler = LambdaLR(optimizer, lr_lambda=lr_schedule)
    aggregator = DifferentiableSceneAggregator()

    # EMA
    ema_model = deepcopy(model.module if ddp_enabled else model).to(device)
    ema_model.eval()
    for param in ema_model.parameters():
        param.requires_grad = False

    # Resume：恢复训练状态
    start_epoch = 0
    global_step = 0
    if args.resume:
        resume_path = args.resume_path
        if not resume_path:
            if not os.path.exists(ckpt_root):
                raise ValueError(
                    f"--resume is set but ckpt root not found: {ckpt_root}"
                )
            candidates = []
            for root, _, files in os.walk(ckpt_root):
                for fname in files:
                    if fname.startswith("checkpoint_") and fname.endswith(".pt"):
                        candidates.append(os.path.join(root, fname))
            if not candidates:
                raise ValueError(
                    f"--resume is set but no checkpoint found under {ckpt_root}"
                )
            resume_path = max(candidates, key=os.path.getmtime)
        ckpt = torch.load(resume_path, map_location="cpu")
        (model.module if ddp_enabled else model).load_state_dict(
            ckpt["model"], strict=args.resume_strict
        )
        if "ema" in ckpt:
            ema_model.load_state_dict(ckpt["ema"], strict=args.resume_strict)
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = int(ckpt.get("epoch", 0))
        global_step = int(ckpt.get("global_step", 0))
        if rank == 0:
            logger.info(
                "Resumed from %s: start_epoch=%s, global_step=%s",
                resume_path,
                start_epoch,
                global_step,
            )

    metric_comp = None
    if rank == 0:
        metric_comp = MetricComputer(device=device, use_lpips=False)
        logger.info("[Metrics] MetricComputer ready (lpips=%s) for train log.", metric_comp.lpips is not None)

    # Training Loop
    total_steps = max(len(dataloader) * args.max_epoch, 1)
    for epoch in range(start_epoch, args.max_epoch):
        if sampler is not None:
            sampler.set_epoch(epoch)
        if hasattr(dataset, "set_epoch"):
            dataset.set_epoch(epoch)
        pbar = tqdm(dataloader, disable=rank != 0)
        for batch in pbar:
            batch = move_to_device(batch, device)

            optimizer.zero_grad(set_to_none=True)
            
            if batch["semantic"].dim() != 5:
                raise ValueError(
                    f"Expected batch['semantic'] to be 5D [B, T, V, H, W], "
                    f"got shape {batch['semantic'].shape}"
                )

            batch_size = batch["semantic"].shape[0]
            num_frames = batch["semantic"].shape[1]

            do_log_metrics = (rank == 0 and global_step % args.log_interval == 0)
            train_preds = [] if do_log_metrics else None
            train_gts = [] if do_log_metrics else None
            do_debug_hook = (
                rank == 0
                and args.debug_hook_enable
                and (global_step % debug_hook_interval == 0)
            )

            total_loss = 0.0
            lifespan_loss = torch.tensor(0.0, device=device, dtype=torch.float32)
            loss_accum = None

            # 按时间 t 批量跑网络
            frame_outputs_batch = []
            mv_filter_cfg = build_mv_filter_cfg(global_step, total_steps)
            for t in range(num_frames):
                inputs_t = {
                    "semantic": batch["semantic"][:, t],
                    "depth": batch["depth"][:, t],
                    "intrinsics": batch["intrinsics"][:, t],
                    "c2e": batch["c2e"][:, t],
                    "e2c": batch["e2c"][:, t],
                    "ego2global": batch["ego2global"][:, t],
                    "mv_filter": mv_filter_cfg,
                }
                if "weather" in batch:
                    inputs_t["weather"] = batch["weather"][:, t]
                if "daytime" in batch:
                    inputs_t["daytime"] = batch["daytime"][:, t]
                if "sky_mask" in batch:
                    inputs_t["sky_mask"] = batch["sky_mask"][:, t]
                    
                out_t = model(inputs_t, return_points_only=True)
                frame_outputs_batch.append(out_t)

            # 按样本 b 串行做 aggregator + 渲染 + 损失
            step_stats_accum = {}
            step_stats_count = 0
            for b in range(batch_size):
                frame_outputs = []
                for t in range(num_frames):
                    out_t = frame_outputs_batch[t]
                    out_bt = {}
                    for k, v in out_t.items():
                        if isinstance(v, torch.Tensor) and v.dim() >= 1 and v.shape[0] == batch_size:
                            out_bt[k] = v[b : b + 1]
                        else:
                            out_bt[k] = v
                    frame_outputs.append(out_bt)

                aligned_outputs = pad_sequence_outputs(frame_outputs)
                
                if "sh" not in aligned_outputs and "rgb_sh" in aligned_outputs:
                    aligned_outputs["sh"] = aligned_outputs["rgb_sh"]
                
                ego2global = batch["ego2global"][b, :num_frames]
                render_inputs = aggregator.aggregate_and_distribute(
                    aligned_outputs,
                    ego2global_batch=ego2global,
                )

                # 使用聚合后的点云逐帧渲染
                images = []
                depths = []
                alphas = []
                for t in range(num_frames):
                    inputs_render = {
                        "semantic": batch["semantic"][b : b + 1, t],
                        "depth": batch["depth"][b : b + 1, t],
                        "intrinsics": batch["intrinsics"][b : b + 1, t],
                        "c2e": batch["c2e"][b : b + 1, t],
                        "e2c": batch["e2c"][b : b + 1, t],
                        "ego2global": batch["ego2global"][b : b + 1, t],
                    }
                    if "weather" in batch:
                        inputs_render["weather"] = batch["weather"][b : b + 1, t]
                    if "daytime" in batch:
                        inputs_render["daytime"] = batch["daytime"][b : b + 1, t]
                    if "sky_mask" in batch:
                        inputs_render["sky_mask"] = batch["sky_mask"][b : b + 1, t]
                    
                    global_feat_all = frame_outputs_batch[t].get("global_feat", None)
                    if global_feat_all is None:
                        raise ValueError(
                            f"Frame {t} missing 'global_feat'."
                        )
                    global_feat = global_feat_all[b : b + 1].float()
                    
                    inputs_render["points_fg"] = render_inputs[t]
                    inputs_render["global_feat"] = global_feat
                    render_out = model(inputs_render)
                    images.append(render_out["render_images"][0])
                    depths.append(render_out["render_depths"][0])
                    alphas.append(render_out["render_alphas"][0])

                outputs = {
                    "render_images": torch.stack(images, dim=0),
                    "render_depths": torch.stack(depths, dim=0),
                    "render_alphas": torch.stack(alphas, dim=0),
                    "xyz": aligned_outputs["xyz"],
                    "opacity": aligned_outputs["opacity"],
                }
                if "lifespan" in aligned_outputs:
                    outputs["lifespan"] = aligned_outputs["lifespan"]
                if "dynamic_mask" in aligned_outputs:
                    outputs["dynamic_mask"] = aligned_outputs["dynamic_mask"]
                if "valid_points_count" in aligned_outputs:
                    outputs["valid_points_count"] = aligned_outputs["valid_points_count"]
                if "valid_points_mask" in aligned_outputs:
                    outputs["valid_points_mask"] = aligned_outputs["valid_points_mask"]

                if do_log_metrics:
                    train_preds.append(outputs["render_images"].detach())
                    train_gts.append(batch["gt_image"][b, :num_frames].detach())

                if b == 0 and do_debug_hook:
                    run_debug_hook(
                        batch=batch,
                        outputs=outputs,
                        render_inputs=render_inputs,
                        step=global_step,
                        out_dir=debug_hook_dir,
                        tb_logger=tb_logger,
                        cams=dataset.cams,
                    )

                # 计算损失
                loss, loss_dict = loss_fn(
                    {"gt_image": batch["gt_image"][b, :num_frames]},
                    outputs,
                    global_step=global_step,
                )
                
                # 天空 alpha 正则
                if args.lambda_sky_alpha > 0 and "render_alphas" in outputs:
                    if "sky_mask" in batch:
                        sky_mask = batch["sky_mask"][b, :num_frames]
                        sky_alpha_loss = compute_sky_alpha_loss_from_mask(
                            outputs["render_alphas"],
                            sky_mask,
                        )
                    else:
                        gt_depth = batch["depth"][b, :num_frames]
                        sky_alpha_loss = compute_sky_alpha_loss(
                            outputs["render_alphas"],
                            gt_depth,
                            threshold=0.98
                        )
                    loss = loss + args.lambda_sky_alpha * sky_alpha_loss
                    loss_dict["loss/sky_alpha"] = float(sky_alpha_loss.item())
                
                total_loss = total_loss + loss
                lifespan_loss = lifespan_loss + compute_lifespan_loss_from_outputs(
                    outputs, device
                )

                if loss_accum is None:
                    loss_accum = {k: 0.0 for k in loss_dict}
                for k, v in loss_dict.items():
                    loss_accum[k] = loss_accum.get(k, 0.0) + float(v)

                # 收集统计信息（按样本累积，最后取平均）
                step_stats = collect_step_stats(
                    outputs=outputs,
                    batch=batch,
                    aligned_outputs=aligned_outputs,
                    device=device,
                )
                for k, v in step_stats.items():
                    step_stats_accum[k] = step_stats_accum.get(k, 0.0) + float(v)
                step_stats_count += 1

            total_loss = total_loss / float(batch_size)
            lifespan_loss = lifespan_loss / float(batch_size)
            loss_dict = {
                k: v / float(batch_size) for k, v in (loss_accum or {}).items()
            }
            
            if step_stats_count > 0:
                loss_dict.update(
                    {k: v / float(step_stats_count) for k, v in step_stats_accum.items()}
                )

            total_loss = total_loss + args.lambda_lifespan * lifespan_loss
            loss_dict["loss/total"] = float(total_loss.item())
            loss_dict["loss/lifespan"] = float(lifespan_loss.item())
            
            # Backward / Optimizer Step
            total_loss.backward()
            optimizer.step()
            scheduler.step()
            update_ema(ema_model, model.module if ddp_enabled else model, decay=0.9999)

            # Logging
            if rank == 0 and global_step % args.log_interval == 0:
                if train_preds is not None and len(train_preds) > 0 and metric_comp is not None:
                    pred_stack = torch.stack(train_preds, dim=0)
                    gt_stack = torch.stack(train_gts, dim=0)
                    with torch.no_grad():
                        m = metric_comp(pred_stack, gt_stack, clamp=True)
                    for k, v in m.items():
                        if isinstance(v, float) and v != v:
                            continue
                        loss_dict[f"metrics/{k}"] = float(v)

                lr = optimizer.param_groups[0]["lr"]
                num_frames_show = batch["semantic"].shape[1]
                pbar.set_postfix({"step": global_step, "loss": f"{total_loss.item():.3f}", "T": num_frames_show})

                block = run_logger.format_block(
                    epoch=epoch,
                    step=global_step,
                    lr=float(lr),
                    T=num_frames_show,
                    scalars=loss_dict,
                )
                pbar.write(block)
                run_logger.log_step(block)
                
                tb_logger.log_train(
                    step=global_step,
                    loss_dict=loss_dict,
                    total_loss=float(total_loss.item()),
                    lifespan_loss=float(lifespan_loss.item()),
                    lr=float(lr),
                )
                
                jsonl_logger.write(
                    step=global_step,
                    epoch=epoch,
                    lr=float(lr),
                    scalars=loss_dict,
                )

            global_step += 1
        
        # Checkpointing
        if rank == 0 and epoch > 0 and epoch % args.save_ckpt_epoch == 0:
            model_to_save = model.module if ddp_enabled else model
            full_ckpt_path = os.path.join(ckpt_dir, f"checkpoint_epoch_{epoch}.pt")
            torch.save(
                {
                    "model": model_to_save.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "ema": ema_model.state_dict(),
                    "epoch": epoch,
                    "global_step": global_step,
                },
                full_ckpt_path,
            )
            run_logger.log_checkpoint(
                step=global_step,
                epoch=epoch,
                ckpt_path=full_ckpt_path,
                weights_path=None,
                loss=0.0,
            )

    # 保存最后一个 epoch 的 checkpoint
    if rank == 0:
        final_epoch = args.max_epoch - 1
        if final_epoch > 0 and final_epoch % args.save_ckpt_epoch != 0:
            model_to_save = model.module if ddp_enabled else model
            full_ckpt_path = os.path.join(ckpt_dir, f"checkpoint_epoch_{final_epoch}_final.pt")
            torch.save(
                {
                    "model": model_to_save.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "ema": ema_model.state_dict(),
                    "epoch": final_epoch,
                    "global_step": global_step,
                },
                full_ckpt_path,
            )
            run_logger.log_checkpoint(
                step=global_step,
                epoch=final_epoch,
                ckpt_path=full_ckpt_path,
                weights_path=None,
                loss=0.0,
            )
            logger.info("[Final] Saved final checkpoint at epoch %d", final_epoch)

    if rank == 0:
        tb_logger.close()
    if ddp_enabled:
        dist.destroy_process_group()


if __name__ == "__main__":
    main(parse_args())


"""
参数说明
----------

训练示例
--------
# 单帧训练（快速验证）
torchrun --nproc_per_node=1 train.py \
  --data_root ../data/nuscenes \
  --info_pkl ../data/nuscenes_mini_infos_temporal_train_scene_v2.pkl \
  --render_output_path ../data/results/video/render_maps_2Hz_mini/train \
  --results_dir /root/autodl-tmp/data/results/GS \
  --num_frames 1 \
  --sample_stride 1 \
  --batch_size 1 \
  --num_workers 0 \
  --max_epoch 50 \
  --log_interval 50 \
  --save_ckpt_epoch 5 \
  --debug_hook_enable \
  --debug_hook_interval 50

# 多帧时序聚合训练（T=4，正常训练设置）
torchrun --nproc_per_node=1 train.py \
  --data_root ../data/nuscenes \
  --info_pkl ../data/nuscenes_mini_infos_temporal_train_scene_v2.pkl \
  --render_output_path ../data/results/video/render_maps_2Hz_mini/train \
  --results_dir /root/autodl-tmp/data/results/GS \
  --num_frames 4 \
  --sample_stride 1 \
  --batch_size 1 \
  --num_workers 0 \
  --max_epoch 20 \
  --log_interval 50 \
  --save_ckpt_epoch 5

"""
