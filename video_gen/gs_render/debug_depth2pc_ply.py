#!/usr/bin/env python3
"""
Export a point cloud directly from depth2pc using GT depth + e2c for quick debugging.
"""
import argparse
import os
from typing import List, Tuple

import numpy as np
import torch

from dataset.dataset import GuassianDataset
from gaussian_model.utils import depth2pc


def _parse_args():
    p = argparse.ArgumentParser(description="Export depth2pc point cloud to PLY")
    p.add_argument("--data_root", type=str, required=True)
    p.add_argument("--info_pkl", type=str, required=True)
    p.add_argument("--render_output_path", type=str, required=True)
    p.add_argument("--scene_name", type=str, required=True)
    p.add_argument("--frame_idx", type=int, required=True, help="Start index inside the scene")
    p.add_argument("--split", type=str, default="train", choices=["train", "val", "test"])
    p.add_argument("--out_ply", type=str, required=True)
    p.add_argument("--cam", type=str, default="all", help="Camera name or index, default=all")
    p.add_argument("--stride", type=int, default=4, help="Pixel stride for subsampling")
    p.add_argument("--min_depth", type=float, default=0.1, help="Minimum depth in meters")
    p.add_argument("--max_points", type=int, default=0, help="Randomly sample up to this many points (0=disable)")
    p.add_argument("--use_semantic_mask", action="store_true", help="Keep only semantic>0 pixels")
    p.add_argument("--use_sky_mask", action="store_true", help="Remove sky pixels if available")
    return p.parse_args()


def _select_views(cam_arg: str, cams: List[str]) -> List[int]:
    if cam_arg == "all":
        return list(range(len(cams)))
    if cam_arg.isdigit():
        idx = int(cam_arg)
        if idx < 0 or idx >= len(cams):
            raise ValueError(f"cam index {idx} out of range [0, {len(cams) - 1}]")
        return [idx]
    if cam_arg in cams:
        return [cams.index(cam_arg)]
    raise ValueError(f"Unknown cam={cam_arg}. Use index or one of {cams}.")


def _write_ply(path: str, xyz: np.ndarray, rgb: np.ndarray) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    n = xyz.shape[0]
    header = (
        "ply\n"
        "format ascii 1.0\n"
        f"element vertex {n}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    )
    with open(path, "w", encoding="utf-8") as f:
        f.write(header)
        for i in range(n):
            x, y, z = xyz[i]
            r, g, b = rgb[i]
            f.write(f"{x:.6f} {y:.6f} {z:.6f} {int(r)} {int(g)} {int(b)}\n")


def main():
    args = _parse_args()
    dataset = GuassianDataset(
        data_root=args.data_root,
        info_pkl=args.info_pkl,
        render_output_path=args.render_output_path,
        split=args.split,
        return_len=1,
        random_sample=False,
    )

    seq = dataset.get_sequence(args.scene_name, args.frame_idx, 1)
    depth_seq = seq["depth"][0]  # [V, 1, H, W]
    intrinsics = seq["intrinsics"][0]  # [V, 3, 3]
    e2c = seq["e2c"][0]  # [V, 4, 4]
    semantic = seq.get("semantic", None)
    sky_mask = seq.get("sky_mask", None)

    cams = dataset.cams
    view_ids = _select_views(args.cam, cams)

    color_table = [
        (255, 0, 0),
        (0, 255, 0),
        (0, 0, 255),
        (255, 255, 0),
        (255, 0, 255),
        (0, 255, 255),
    ]

    all_xyz = []
    all_rgb = []

    for v in view_ids:
        depth_norm = depth_seq[v]  # [1, H, W]
        depth_metric = depth_norm * float(dataset.max_depth)
        H, W = depth_metric.shape[-2:]

        mask = depth_metric[0] > args.min_depth
        if args.use_semantic_mask and semantic is not None:
            mask = mask & (semantic[0, v] > 0)
        if args.use_sky_mask and sky_mask is not None:
            mask = mask & (~sky_mask[0, v])

        if args.stride > 1:
            stride_mask = torch.zeros_like(mask, dtype=torch.bool)
            stride_mask[:: args.stride, :: args.stride] = True
            mask = mask & stride_mask

        mask_flat = mask.reshape(-1)
        pts = depth2pc(
            depth_metric.unsqueeze(0),
            e2c[v].unsqueeze(0),
            intrinsics[v].unsqueeze(0),
        )[0]  # [H*W, 3]
        pts = pts[mask_flat]

        all_xyz.append(pts.cpu().numpy())
        color = np.array(color_table[v % len(color_table)], dtype=np.uint8)
        all_rgb.append(np.repeat(color[None, :], pts.shape[0], axis=0))

    if not all_xyz:
        raise RuntimeError("No valid points selected. Check masks or depth range.")

    xyz = np.concatenate(all_xyz, axis=0)
    rgb = np.concatenate(all_rgb, axis=0)

    if args.max_points and xyz.shape[0] > args.max_points:
        idx = np.random.choice(xyz.shape[0], size=args.max_points, replace=False)
        xyz = xyz[idx]
        rgb = rgb[idx]

    _write_ply(args.out_ply, xyz, rgb)
    print(f"Saved {xyz.shape[0]} points to {args.out_ply}")


if __name__ == "__main__":
    main()
