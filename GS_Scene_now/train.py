"""Training entry point for GS_Scene.

cd /root/UniScene-Unified-Occupancy-centric-Driving-Scene-Generation/GS_Scene && PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256,expandable_segments:True \
    torchrun --nproc_per_node=1 train.py \
      --config configs/base.yaml \
      --override configs/train_gs_scene.yaml \
      --batch_size 1 \
      --grad_accum 2 \
      --num_workers 12 \
      --use_checkpoint \
      --val_split train \
      --export_vis --export_ply --export_gif
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from config import AppConfig
from datasets import VoxelDataset, voxel_collate_fn
from losses import Occ2GaussianCriterion
from models import GeoRefiner
from train.args import parse_args, resolve_layout_root
from train.loops import train_step, validate_epoch
from train.runtime import cleanup_dist, is_dist, is_main, seed_everything, setup_dist
from utils.loss_scheduler import (
    TrainingPhaseScheduler,
    apply_full_config,
    phase_from_loss_config,
    phases_from_yaml_list,
)
from utils.result_export import ValidationResultExporter
from utils.training_checkpoint import (
    load_training_checkpoint,
    save_training_checkpoint,
)
from utils.training_logging import ScalarWriter, extract_scalar_log_dict, summarize_step_log

logger = logging.getLogger("train")


def _build_dataset(
    config: AppConfig,
    split: str,
    info_pkl: str,
    layout_root: str | None,
) -> VoxelDataset:
    dataset_cfg = config.dataset
    return VoxelDataset(
        data_root=dataset_cfg.data_root,
        info_pkl=info_pkl,
        voxel_root=dataset_cfg.voxel_root,
        layout_root=layout_root,
        semantic_mask_root=dataset_cfg.semantic_mask_root,
        lidar_depth_root=dataset_cfg.lidar_depth_root,
        dense_normal_root=dataset_cfg.dense_normal_root,
        split=split,
        Tframe=dataset_cfg.Tframe,
        sample_stride=dataset_cfg.sample_stride,
        resize=dataset_cfg.resize,
        dynamic_mask_source=dataset_cfg.dynamic_mask_source,
        dynamic_vel_thresh=dataset_cfg.dynamic_vel_thresh,
    )


def main() -> None:
    config = parse_args()
    seed_everything(config.seed)
    setup_dist()

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    device = torch.device("cuda", local_rank)

    trainer_cfg = config.trainer
    model_cfg = config.model
    dataset_cfg = config.dataset

    scene_root = Path(__file__).resolve().parent
    log_dir = scene_root / "log"
    log_dir.mkdir(parents=True, exist_ok=True)
    result_dir = Path(trainer_cfg.result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)
    save_dir = Path(trainer_cfg.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO if is_main() else logging.WARNING,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    if is_main():
        file_handler = logging.FileHandler(log_dir / "train.log")
        file_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
        logger.addHandler(file_handler)
        logger.info("Config: %s", json.dumps(asdict(config), ensure_ascii=False, indent=2))
        logger.info("Log dir: %s", log_dir)
        logger.info("Checkpoint dir: %s", save_dir)
        logger.info("Result dir: %s", result_dir)

    if dataset_cfg.semantic_mask_root is None and dataset_cfg.dynamic_mask_source != "gt_box_velocity":
        dataset_cfg.dynamic_mask_source = "gt_box_velocity"
        if is_main():
            logger.warning("semantic_mask_root is None, force dynamic_mask_source=gt_box_velocity")

    train_layout_root = resolve_layout_root(dataset_cfg.layout_root, split="train")
    val_layout_root = resolve_layout_root(dataset_cfg.layout_root, split="val")
    if is_main():
        logger.info("Resolved layout_root(train): %s", train_layout_root)
        logger.info("Resolved layout_root(val): %s", val_layout_root)

    train_dataset = _build_dataset(
        config,
        split="train",
        info_pkl=dataset_cfg.train_info_pkl,
        layout_root=train_layout_root,
    )
    train_sampler = DistributedSampler(train_dataset, shuffle=True) if is_dist() else None
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=trainer_cfg.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=trainer_cfg.num_workers,
        collate_fn=voxel_collate_fn,
        pin_memory=True,
        drop_last=True,
    )

    if is_main():
        logger.info("Dataset: %s", train_dataset)
        logger.info("Batches per epoch: %d", len(train_dataloader))

    val_dataloader = None
    val_exporter = None
    if trainer_cfg.run_val:
        val_split_name = "val" if trainer_cfg.val_split == "val" else "train"
        val_info_pkl = dataset_cfg.val_info_pkl if trainer_cfg.val_split == "val" else dataset_cfg.train_info_pkl
        val_layout_root = val_layout_root if trainer_cfg.val_split == "val" else train_layout_root
        val_dataset = _build_dataset(
            config,
            split=val_split_name,
            info_pkl=val_info_pkl,
            layout_root=val_layout_root,
        )
        val_dataloader = DataLoader(
            val_dataset,
            batch_size=trainer_cfg.batch_size,
            shuffle=False,
            num_workers=trainer_cfg.num_workers,
            collate_fn=voxel_collate_fn,
            pin_memory=True,
            drop_last=False,
        )
        if is_main():
            logger.info(
                "Validation dataset split=%s, batches=%d",
                val_split_name,
                len(val_dataloader),
            )
            if trainer_cfg.export_vis:
                video_format = str(trainer_cfg.export_video_format).lower()
                export_gif = trainer_cfg.export_gif
                export_mp4 = trainer_cfg.export_mp4
                if video_format == "gif":
                    export_gif, export_mp4 = True, False
                elif video_format == "mp4":
                    export_gif, export_mp4 = False, True
                elif video_format == "both":
                    export_gif, export_mp4 = True, True
                val_exporter = ValidationResultExporter(
                    result_dir=result_dir,
                    num_classes=model_cfg.num_classes,
                    anchor_batch=trainer_cfg.vis_anchor_batch,
                    anchor_b=trainer_cfg.vis_anchor_b,
                    anchor_t=trainer_cfg.vis_anchor_t,
                    anchor_view=trainer_cfg.vis_anchor_view,
                    sequence_fps=trainer_cfg.sequence_fps,
                    export_gif=export_gif,
                    export_mp4=export_mp4,
                    export_compact_vis=trainer_cfg.export_compact_vis,
                )

    model = GeoRefiner.from_config(model_cfg).to(device)
    if is_dist():
        model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)
    raw_model = model.module if is_dist() else model

    if is_main():
        n_params = sum(p.numel() for p in model.parameters())
        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logger.info("Parameters: %s total, %s trainable", f"{n_params:,}", f"{n_train:,}")

    criterion = Occ2GaussianCriterion(config.loss_criterion).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=trainer_cfg.lr,
        weight_decay=trainer_cfg.weight_decay,
    )

    def lr_lambda(step: int) -> float:
        if step < trainer_cfg.warmup_iters:
            return (step + 1) / max(trainer_cfg.warmup_iters, 1)
        return 1.0

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    amp_enabled = trainer_cfg.amp_dtype != "off"
    scaler_enabled = trainer_cfg.amp_dtype == "fp16"
    amp_dtype = torch.float16 if trainer_cfg.amp_dtype == "fp16" else torch.bfloat16
    scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled)

    scheduler_phases = phases_from_yaml_list(trainer_cfg.phases)
    if not scheduler_phases:
        fallback_phase = phase_from_loss_config(config.loss_criterion)
        fallback_phase.struct_weight = trainer_cfg.struct_weight
        fallback_phase.render_weight = trainer_cfg.render_weight
        fallback_phase.temporal_weight = trainer_cfg.temporal_weight
        fallback_phase.train_render_use_budget_mask = False
        fallback_phase.train_render_budget_warmup_epochs = 0
        scheduler_phases = [fallback_phase]

    transition_epochs = [
        int(x.strip())
        for x in trainer_cfg.phase_transition_epochs.split(",")
        if x.strip()
    ] if trainer_cfg.phase_transition_epochs else []
    phase_scheduler = TrainingPhaseScheduler(
        phases=scheduler_phases,
        transition_epochs=transition_epochs,
        plateau_metric=trainer_cfg.phase_plateau_metric,
        plateau_patience=trainer_cfg.phase_plateau_patience,
        ramp_steps=trainer_cfg.phase_ramp_steps,
        enabled=trainer_cfg.phase_scheduler and len(scheduler_phases) > 1,
    )

    start_epoch = 0
    global_step = 0
    if trainer_cfg.resume:
        start_epoch, global_step, ckpt_args, phase_state = load_training_checkpoint(
            resume=trainer_cfg.resume,
            model=raw_model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            use_amp=scaler_enabled,
            model_strict=True,
        )
        if phase_state is not None and trainer_cfg.phase_scheduler:
            phase_scheduler.load_state_dict(phase_state)
        if is_main():
            logger.info("Resumed from epoch %d, step %d", start_epoch, global_step)
            if ckpt_args:
                logger.info("Checkpoint config loaded (%d keys)", len(ckpt_args))

    if trainer_cfg.reset_color_head:
        raw_model.reset_color_branches()
        if is_main():
            logger.info("RGB color branches were reset via raw_model.reset_color_branches()")

    apply_full_config(
        criterion,
        model,
        phase_scheduler.get_full_config(global_step),
        logger_fn=logger.info if is_main() else None,
    )

    scalar_writer = ScalarWriter(Path(trainer_cfg.tb_logdir), enabled=True, is_main=is_main())

    if trainer_cfg.run_val and val_dataloader is not None and trainer_cfg.resume is None and is_main():
        logger.info("Exporting initial Gaussian scene (epoch 0, max_batches=1) for inspection.")
        initial_phase_cfg = phase_scheduler.get_full_config(global_step)
        validate_epoch(
            model=model,
            dataloader=val_dataloader,
            device=device,
            num_views=trainer_cfg.val_num_views,
            semantic_dim=model_cfg.num_classes,
            max_batches=1,
            epoch=0,
            exporter=val_exporter,
            export_ply=trainer_cfg.export_ply,
            ply_color_mode=trainer_cfg.ply_color_mode,
            render_max_distance=trainer_cfg.render_max_distance,
            render_max_gaussians=trainer_cfg.render_max_gaussians,
            dense_decoder_mode=model_cfg.rgb_dense_decoder_mode,
            use_budget_mask=bool(initial_phase_cfg.get("val_use_budget_mask", False)),
            collect_budgeted_diagnostics=bool(
                initial_phase_cfg.get("val_collect_budgeted_diagnostics", True)
            ),
            temporal_decay_enabled=bool(initial_phase_cfg.get("temporal_decay_enabled", False)),
            rgb_pass_start_epoch=int(getattr(config.loss_criterion, "rgb_pass_start_epoch", 0)),
        )
        torch.cuda.empty_cache()

    for epoch in range(start_epoch, trainer_cfg.epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        if phase_scheduler.needs_freeze_update():
            apply_full_config(
                criterion,
                model,
                phase_scheduler.get_full_config(global_step),
                logger_fn=logger.info if is_main() else None,
            )

        model.train()
        epoch_loss = 0.0
        epoch_start = time.time()
        last_log_dict: dict[str, torch.Tensor] = {}

        optimizer.zero_grad(set_to_none=True)
        try:
            for batch_idx, batch in enumerate(train_dataloader):
                iter_start = time.time()
                phase_runtime_cfg = phase_scheduler.get_full_config(global_step)
                if phase_scheduler.is_ramping(global_step):
                    criterion.apply_ramp_config(phase_runtime_cfg)

                with torch.amp.autocast("cuda", enabled=amp_enabled, dtype=amp_dtype):
                    loss, log_dict = train_step(
                        model=model,
                        criterion=criterion,
                        batch=batch,
                        device=device,
                        num_views_per_iter=trainer_cfg.num_views_per_iter,
                        semantic_dim=model_cfg.num_classes,
                        grad_accum_steps=trainer_cfg.grad_accum,
                        temporal_dynamic_max_points=trainer_cfg.temporal_dynamic_max_points,
                        render_max_distance=trainer_cfg.render_max_distance,
                        render_max_gaussians=trainer_cfg.render_max_gaussians,
                        struct_weight=phase_runtime_cfg.get("struct_weight", trainer_cfg.struct_weight),
                        render_weight=phase_runtime_cfg.get("render_weight", trainer_cfg.render_weight),
                        temporal_weight=phase_runtime_cfg.get("temporal_weight", trainer_cfg.temporal_weight),
                        sem_noise_rate=trainer_cfg.sem_noise_rate,
                        num_sem_classes=model_cfg.num_classes,
                        global_step=global_step,
                        dyn_aux_every_n=model_cfg.dyn_aux_every_n,
                        dense_decoder_mode=model_cfg.rgb_dense_decoder_mode,
                        epoch=epoch,
                        train_render_use_budget_mask=bool(
                            phase_runtime_cfg.get("train_render_use_budget_mask", False)
                        ),
                        train_render_budget_warmup_epochs=int(
                            phase_runtime_cfg.get("train_render_budget_warmup_epochs", 0)
                        ),
                        temporal_decay_enabled=bool(
                            phase_runtime_cfg.get("temporal_decay_enabled", False)
                        ),
                    )

                if scaler_enabled:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

                if (batch_idx + 1) % trainer_cfg.grad_accum == 0:
                    if trainer_cfg.grad_clip > 0:
                        if scaler_enabled:
                            scaler.unscale_(optimizer)
                        nn.utils.clip_grad_norm_(model.parameters(), trainer_cfg.grad_clip)
                    if scaler_enabled:
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    scheduler.step()
                    global_step += 1

                epoch_loss += loss.item()

                if is_main() and batch_idx % trainer_cfg.log_every == 0:
                    lr_now = optimizer.param_groups[0]["lr"]
                    step_summary = summarize_step_log(
                        log_dict=log_dict,
                        total_loss=loss.item(),
                        lr=lr_now,
                        iter_sec=time.time() - iter_start,
                    )
                    scalar_log = extract_scalar_log_dict(log_dict)

                    line_parts = [
                        f"[Epoch {epoch + 1}/{trainer_cfg.epochs}][Batch {batch_idx}/{len(train_dataloader)}]",
                        f"total={step_summary['loss_total']:.4f}",
                        f"struct={step_summary['loss_3d']:.4f}",
                        f"render={step_summary['loss_render']:.4f}",
                    ]
                    if "struct/generated_gaussian_count" in scalar_log:
                        line_parts.append(
                            "gauss("
                            f"gen={scalar_log['struct/generated_gaussian_count']:.0f} "
                            f"keep={scalar_log.get('struct/budget_keep_gaussian_count', 0.0):.0f} "
                            f"keep_ratio={100.0 * scalar_log.get('struct/budget_keep_ratio_actual', 0.0):.2f}% "
                            f"render={scalar_log.get('render/rendered_gaussian_count_mean', 0.0):.0f})"
                        )
                    render_detail_keys = (
                        ("render/rgb_fidelity", "rgb"),
                        ("render/rgb_l1", "l1"),
                        ("render/rgb_ssim", "ssim"),
                        ("render/rgb_lpips", "lp"),
                        ("render/rgb_chroma", "chr"),
                        ("render/rgb_anchor", "anc"),
                        ("render/opacity_stabilization", "op_stab"),
                        ("render/opacity_active_mean", "op_mean"),
                        ("render/scene_alpha_mean", "scene_a"),
                        ("rgb/prior_conf_invisible_mean", "prior_inv"),
                        ("rgb/prior_mix_mean", "mix"),
                        ("sky/rgb_loss", "sky_rgb"),
                        ("sky/opacity_stabilization", "sky_op"),
                        ("sky/alpha_mean", "sky_a"),
                    )
                    render_parts = [
                        f"{label}={scalar_log[key]:.4f}"
                        for key, label in render_detail_keys
                        if key in scalar_log
                    ]
                    if render_parts:
                        line_parts.append("(" + " ".join(render_parts) + ")")
                    if "struct/occ" in scalar_log or "struct/sem3d" in scalar_log or "struct/budget_count" in scalar_log:
                        struct_parts = []
                        for key, label in (
                            ("struct/occ", "occ"),
                            ("struct/sem3d", "sem3d"),
                            ("struct/budget_count", "bud"),
                            ("struct/soft_active_count_mean", "soft_keep"),
                            ("struct/hard_keep_count_mean", "hard_keep"),
                        ):
                            if key in scalar_log:
                                struct_parts.append(f"{label}={scalar_log[key]:.4f}")
                        if struct_parts:
                            line_parts.append("struct_raw(" + " ".join(struct_parts) + ")")
                    for key, label in (
                        ("temporal/dynamic", "dyn"),
                        ("render/normal_dense", "nrm"),
                        ("temporal/lifespan", "life"),
                    ):
                        if key in scalar_log:
                            line_parts.append(f"{label}={scalar_log[key]:.4f}")
                    line_parts.append(f"lr={step_summary['lr']:.2e}")
                    line_parts.append(f"it={step_summary['iter_sec']:.3f}s")
                    logger.info(" ".join(line_parts))
                    scalar_dict = dict(scalar_log)
                    scalar_dict.update({
                        "train/loss_total": step_summary["loss_total"],
                        "train/loss_3d": step_summary["loss_3d"],
                        "train/loss_2d": step_summary["loss_2d"],
                        "train/loss_render": step_summary["loss_render"],
                        "train/loss_temporal": step_summary["loss_temporal"],
                        "train/lr": step_summary["lr"],
                        "train/iter_sec": step_summary["iter_sec"],
                    })
                    scalar_writer.add_scalars(global_step, scalar_dict)
                last_log_dict = log_dict
        except RuntimeError as exc:
            # 捕获 CUDA OOM，自动保存当前训练状态，方便下次从最近进度恢复。
            if "out of memory" in str(exc).lower():
                if is_main():
                    logger.error("CUDA OOM detected at epoch %d, batch %d. Saving emergency checkpoint.", epoch + 1, batch_idx)
                torch.cuda.empty_cache()
                try:
                    ckpt_path = save_training_checkpoint(
                        save_dir=save_dir,
                        epoch=epoch,
                        global_step=global_step,
                        model_state=raw_model.state_dict(),
                        optimizer_state=optimizer.state_dict(),
                        scheduler_state=scheduler.state_dict(),
                        scaler_state=(scaler.state_dict() if scaler_enabled else None),
                        args_dict=asdict(config),
                        phase_scheduler_state=phase_scheduler.state_dict() if trainer_cfg.phase_scheduler else None,
                        save_full=trainer_cfg.save_full,
                        save_modular=trainer_cfg.save_modular,
                    )
                    if is_main():
                        logger.error("Emergency checkpoint saved at: %s", ckpt_path)
                except Exception as save_exc:  # noqa: BLE001
                    if is_main():
                        logger.error("Failed to save emergency checkpoint: %s", save_exc)
                # 提前结束训练循环，避免继续报错
                return
            # 非 OOM 错误仍然抛出
            raise

        epoch_time = time.time() - epoch_start
        avg_loss = epoch_loss / max(len(train_dataloader), 1)
        if is_main():
            logger.info("Epoch %d done in %.1fs | avg_loss=%.4f", epoch + 1, epoch_time, avg_loss)
            scalar_writer.add_scalars(global_step, {
                "epoch/avg_loss": avg_loss,
                "epoch/time_sec": epoch_time,
            })
            epoch_record = {
                "epoch": epoch + 1,
                "global_step": global_step,
                "avg_loss": float(avg_loss),
                "epoch_time_sec": float(epoch_time),
            }
            for key, value in extract_scalar_log_dict(last_log_dict).items():
                epoch_record[f"last/{key}"] = value
            with (result_dir / "train_metrics.jsonl").open("a", encoding="utf-8") as file:
                file.write(json.dumps(epoch_record, ensure_ascii=False) + "\n")

        if is_main() and (epoch + 1) % trainer_cfg.save_every == 0:
            ckpt_path = save_training_checkpoint(
                save_dir=save_dir,
                epoch=epoch,
                global_step=global_step,
                model_state=raw_model.state_dict(),
                optimizer_state=optimizer.state_dict(),
                scheduler_state=scheduler.state_dict(),
                scaler_state=(scaler.state_dict() if scaler_enabled else None),
                args_dict=asdict(config),
                phase_scheduler_state=phase_scheduler.state_dict() if trainer_cfg.phase_scheduler else None,
                save_full=trainer_cfg.save_full,
                save_modular=trainer_cfg.save_modular,
            )
            logger.info("Checkpoint saved: %s", ckpt_path)

        if trainer_cfg.run_val and (epoch + 1) % trainer_cfg.val_every == 0:
            if is_dist():
                dist.barrier()
            if is_main() and val_dataloader is not None:
                phase_runtime_cfg = phase_scheduler.get_full_config(global_step)
                val_start = time.time()
                val_metrics = validate_epoch(
                    model=model,
                    dataloader=val_dataloader,
                    device=device,
                    num_views=trainer_cfg.val_num_views,
                    semantic_dim=model_cfg.num_classes,
                    max_batches=trainer_cfg.val_max_batches,
                    epoch=epoch + 1,
                    exporter=val_exporter,
                    export_ply=trainer_cfg.export_ply,
                    ply_color_mode=trainer_cfg.ply_color_mode,
                    render_max_distance=trainer_cfg.render_max_distance,
                    render_max_gaussians=trainer_cfg.render_max_gaussians,
                    dense_decoder_mode=model_cfg.rgb_dense_decoder_mode,
                    use_budget_mask=bool(phase_runtime_cfg.get("val_use_budget_mask", False)),
                    collect_budgeted_diagnostics=bool(
                        phase_runtime_cfg.get("val_collect_budgeted_diagnostics", True)
                    ),
                    temporal_decay_enabled=bool(
                        phase_runtime_cfg.get("temporal_decay_enabled", False)
                    ),
                    rgb_pass_start_epoch=int(getattr(criterion.config, "rgb_pass_start_epoch", 0)),
                )
                logger.info(
                    "Val epoch %d (%.1fs) | NVS: PSNR=%.2f SSIM=%.4f LPIPS=%.4f",
                    epoch + 1,
                    time.time() - val_start,
                    val_metrics.get("val/psnr", 0.0),
                    val_metrics.get("val/ssim", 0.0),
                    val_metrics.get("val/lpips", 0.0),
                )
                scalar_writer.add_scalars(global_step, val_metrics)
                with (result_dir / "val_metrics.jsonl").open("a", encoding="utf-8") as file:
                    file.write(
                        json.dumps(
                            {"epoch": epoch + 1, "global_step": global_step, **val_metrics},
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

                if trainer_cfg.phase_scheduler:
                    phase_changed = phase_scheduler.step(epoch + 1, global_step, val_metrics)
                    if phase_changed:
                        scalar_writer.add_scalars(
                            global_step,
                            {"phase/current": float(phase_scheduler.current_phase)},
                        )
                        if is_main() and (epoch + 1) % trainer_cfg.save_every == 0:
                            ckpt_path = save_training_checkpoint(
                                save_dir=save_dir,
                                epoch=epoch,
                                global_step=global_step,
                                model_state=raw_model.state_dict(),
                                optimizer_state=optimizer.state_dict(),
                                scheduler_state=scheduler.state_dict(),
                                scaler_state=(scaler.state_dict() if scaler_enabled else None),
                                args_dict=asdict(config),
                                phase_scheduler_state=phase_scheduler.state_dict(),
                                save_full=trainer_cfg.save_full,
                                save_modular=trainer_cfg.save_modular,
                            )
                            logger.info(
                                "Checkpoint updated after phase change: %s (phase=%s)",
                                ckpt_path,
                                phase_scheduler.current_phase_name,
                            )
            if is_dist():
                dist.barrier()

        torch.cuda.empty_cache()

    scalar_writer.close()
    cleanup_dist()
    if is_main():
        logger.info("Training complete.")


if __name__ == "__main__":
    main()
