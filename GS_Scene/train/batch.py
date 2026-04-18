from __future__ import annotations

from torch import Tensor

from .types import PreparedBatch


def validate_batch_shapes(
    *,
    gt_images: Tensor,
    sensor2ego: Tensor,
    intrinsics: Tensor,
    ego2global: Tensor | None,
    B: int,
    T: int,
) -> None:
    if gt_images.dim() != 6:
        raise ValueError(f"Expected gt_images rank 6 [B,T,V,3,H,W], got {tuple(gt_images.shape)}")
    if gt_images.shape[0] != B or gt_images.shape[1] != T or gt_images.shape[3] != 3:
        raise ValueError(f"Unexpected gt_images shape {tuple(gt_images.shape)} for B={B}, T={T}")
    if sensor2ego.shape[:3] != gt_images.shape[:3] or sensor2ego.shape[-2:] != (4, 4):
        raise ValueError(
            f"Expected sensor2ego_mat [B,T,V,4,4] aligned with gt_images, got {tuple(sensor2ego.shape)}",
        )
    if intrinsics.shape[:3] != gt_images.shape[:3] or intrinsics.shape[-2:] != (3, 3):
        raise ValueError(
            f"Expected intrinsics_mat [B,T,V,3,3] aligned with gt_images, got {tuple(intrinsics.shape)}",
        )
    if ego2global is not None and (ego2global.shape[:2] != (B, T) or ego2global.shape[-2:] != (4, 4)):
        raise ValueError(
            f"Expected ego2global_mat [B,T,4,4], got {tuple(ego2global.shape)} for B={B}, T={T}",
        )


def _prepare_batch(batch: dict, device, *, require_ego2global: bool) -> PreparedBatch:
    coords = batch["coords"].to(device)
    batch_idxs = batch["batch_idxs"].to(device)
    sem_labels = batch["sem_labels"].to(device)
    bev_map = batch["bev_map"].to(device)
    B = batch["batch_size"]
    T = batch["seq_len"]

    gt_images = batch["gt_images"].to(device)
    sensor2ego = batch["sensor2ego_mat"].to(device)
    intrinsics = batch["intrinsics_mat"].to(device)
    timestamps_us = batch.get("timestamps_us")
    if timestamps_us is not None:
        timestamps_us = timestamps_us.to(device)
    timestamps_rel_sec = batch.get("timestamps_rel_sec")
    if timestamps_rel_sec is not None:
        timestamps_rel_sec = timestamps_rel_sec.to(device)
    timestamps_dggt = batch.get("timestamps_dggt")
    if timestamps_dggt is not None:
        timestamps_dggt = timestamps_dggt.to(device)
    ego2global = batch.get("ego2global_mat")
    if ego2global is not None:
        ego2global = ego2global.to(device)

    validate_batch_shapes(
        gt_images=gt_images,
        sensor2ego=sensor2ego,
        intrinsics=intrinsics,
        ego2global=ego2global,
        B=B,
        T=T,
    )
    if require_ego2global and T > 1 and ego2global is None:
        raise KeyError("Missing 'ego2global_mat' for feed-forward 4D training/validation.")

    _, _, V, _, H, W = gt_images.shape
    return PreparedBatch(
        raw_batch=batch,
        coords=coords,
        batch_idxs=batch_idxs,
        sem_labels=sem_labels,
        bev_map=bev_map,
        gt_images=gt_images,
        sensor2ego=sensor2ego,
        intrinsics=intrinsics,
        timestamps_us=timestamps_us,
        timestamps_rel_sec=timestamps_rel_sec,
        timestamps_dggt=timestamps_dggt,
        ego2global=ego2global,
        B=B,
        T=T,
        V=V,
        H=H,
        W=W,
        device=device,
    )


def prepare_train_batch(batch: dict, device) -> PreparedBatch:
    return _prepare_batch(batch, device, require_ego2global=True)


def prepare_val_batch(batch: dict, device) -> PreparedBatch:
    return _prepare_batch(batch, device, require_ego2global=True)
