"""
Visualize occupancy labels stored in a simple NPZ format.

Expected npz keys (any of the following):
1) GT:
   - semantics: (X, Y, Z) uint8/int semantic labels
   - mask_lidar: (X, Y, Z) uint8/bool, 1 means observed by lidar
   - mask_camera: (X, Y, Z) uint8/bool, 1 means observed by camera
2) Prediction:
   - occ: (X, Y, Z) uint8/int semantic labels
3) Static scene export:
   - semantics: (X, Y, Z) semantic labels
   - origin_world: (3,) world origin of voxel [0,0,0]

It will render three panels (offset in +X):
- all non-free voxels
- lidar-observed non-free voxels
- camera-observed non-free voxels
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import numpy as np
import open3d as o3d

from .occ_gt_utils import EMPTY_LABEL_ID, generate_ego_car_points


# NuScenes Occupancy palette (0-17)
_PALETTE = np.array(
    [
        [0, 0, 0, 255],        # 0: noise/undefined
        [255, 158, 0, 255],    # 1: barrier
        [0, 0, 230, 255],      # 2: bicycle
        [47, 79, 79, 255],     # 3: bus
        [220, 20, 60, 255],    # 4: car
        [255, 69, 0, 255],     # 5: construction_vehicle
        [255, 140, 0, 255],    # 6: motorcycle
        [233, 150, 70, 255],   # 7: pedestrian
        [255, 61, 99, 255],    # 8: traffic_cone
        [112, 128, 144, 255],  # 9: trailer
        [222, 184, 135, 255],  # 10: truck
        [165, 42, 42, 255],    # 11: driveable_surface
        [0, 207, 191, 255],    # 12: other_flat
        [75, 0, 75, 255],      # 13: sidewalk
        [255, 0, 0, 255],      # 14: terrain
        [128, 128, 128, 255],  # 15: manmade
        [0, 175, 0, 255],      # 16: vegetation
        [255, 255, 255, 255],  # 17: free
    ],
    dtype=np.float32,
)
_PALETTE_RGB = _PALETTE[:, :3] / 255.0


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize (semantics, mask_lidar, mask_camera) occupancy npz."
    )
    parser.add_argument(
        "--npz",
        type=str,
        required=True,
        help="Path to labels.npz (contains semantics/mask_lidar/mask_camera).",
    )
    parser.add_argument(
        "--voxel-size",
        type=float,
        nargs=3,
        default=(0.4, 0.4, 0.4),
        help="Voxel size (x y z). Default matches (200,200,16) NuScenes grid.",
    )
    parser.add_argument(
        "--pc-range",
        type=float,
        nargs=6,
        default=(-40.0, -40.0, -1.0, 40.0, 40.0, 5.4),
        help="Point cloud range (xmin ymin zmin xmax ymax zmax).",
    )
    parser.add_argument(
        "--free-label",
        type=int,
        default=EMPTY_LABEL_ID,
        help="Label id treated as free space (filtered out). Default: 17.",
    )
    parser.add_argument(
        "--panel-gap",
        type=float,
        default=1.2,
        help="Gap multiplier between panels along +X.",
    )
    parser.add_argument(
        "--downsample",
        type=int,
        default=1,
        help="Downsample factor (e.g., 2 means keep every 2nd point).",
    )
    parser.add_argument(
        "--bg-black",
        action="store_true",
        help="Use black background.",
    )
    parser.add_argument(
        "--no-ego",
        action="store_true",
        help="Do not render ego car points.",
    )
    return parser.parse_args()


def _load_npz(npz_path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load GT or prediction npz and return (semantics, mask_lidar, mask_camera, origin)."""
    data = np.load(str(npz_path))
    keys = set(data.files)

    if {"semantics", "mask_lidar", "mask_camera"}.issubset(keys):
        semantics = data["semantics"]
        mask_lidar = data["mask_lidar"]
        mask_camera = data["mask_camera"]
    elif "occ" in keys:
        semantics = data["occ"]
        mask_lidar = np.ones_like(semantics, dtype=bool)
        mask_camera = np.ones_like(semantics, dtype=bool)
    elif "semantics" in keys:
        semantics = data["semantics"]
        mask_lidar = np.ones_like(semantics, dtype=bool)
        mask_camera = np.ones_like(semantics, dtype=bool)
    else:
        raise KeyError(
            f"Unsupported npz format in {npz_path}. "
            f"Found keys={sorted(keys)}, expected GT "
            f"('semantics','mask_lidar','mask_camera') or prediction ('occ')."
        )

    origin = data["origin_world"] if "origin_world" in keys else None
    return semantics, mask_lidar, mask_camera, origin


def _build_points(
    semantics: np.ndarray,
    mask: np.ndarray,
    voxel_size: np.ndarray,
    origin: np.ndarray,
    free_label: int,
    offset_x: float,
) -> Tuple[np.ndarray, np.ndarray]:
    mask = mask.astype(bool)
    valid = mask & (semantics != free_label)
    ix, iy, iz = np.nonzero(valid)
    if ix.size == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0,), dtype=np.int64)

    labels = semantics[ix, iy, iz].astype(np.int64)

    x = origin[0] + (ix + 0.5) * voxel_size[0] + offset_x
    y = origin[1] + (iy + 0.5) * voxel_size[1]
    z = origin[2] + (iz + 0.5) * voxel_size[2]
    points = np.stack([x, y, z], axis=-1).astype(np.float32)
    return points, labels


def _points_to_pcd(points: np.ndarray, labels: np.ndarray) -> o3d.geometry.PointCloud:
    if points.shape[0] == 0:
        return o3d.geometry.PointCloud()
    max_label = _PALETTE_RGB.shape[0] - 1
    labels = np.clip(labels, 0, max_label).astype(int)
    colors = _PALETTE_RGB[labels]
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    return pcd


def main() -> None:
    args = _parse_args()
    npz_path = Path(args.npz)
    if not npz_path.exists():
        raise FileNotFoundError(str(npz_path))

    semantics, mask_lidar, mask_camera, origin_world = _load_npz(npz_path)
    voxel_size = np.array(list(map(float, args.voxel_size)), dtype=np.float32)
    pc_range = np.array(list(map(float, args.pc_range)), dtype=np.float32)
    origin = origin_world.astype(np.float32) if origin_world is not None else pc_range[:3]

    grid_x = int(semantics.shape[0])
    panel_offset = grid_x * voxel_size[0] * float(args.panel_gap)

    masks = [
        np.ones_like(semantics, dtype=bool),
        mask_lidar,
        mask_camera,
    ]

    pcds = []
    for i, mask in enumerate(masks):
        pts, lbls = _build_points(
            semantics=semantics,
            mask=mask,
            voxel_size=voxel_size,
            origin=origin,
            free_label=int(args.free_label),
            offset_x=panel_offset * i,
        )
        if args.downsample > 1 and pts.shape[0] > 0:
            pts = pts[:: args.downsample]
            lbls = lbls[:: args.downsample]
        pcds.append(_points_to_pcd(pts, lbls))

    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="Occupancy Labels (3 panels)", width=1400, height=800)
    for pcd in pcds:
        if len(pcd.points) > 0:
            vis.add_geometry(pcd)

    if not args.no_ego:
        ego_points = generate_ego_car_points().astype(np.float32)
        for i in range(3):
            ego = ego_points.copy()
            ego[:, 0] += panel_offset * i
            ego_pcd = o3d.geometry.PointCloud()
            ego_pcd.points = o3d.utility.Vector3dVector(ego)
            vis.add_geometry(ego_pcd)

    axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=2.0, origin=[0, 0, 0])
    vis.add_geometry(axis)

    opt = vis.get_render_option()
    opt.background_color = np.asarray([0, 0, 0]) if args.bg_black else np.asarray([1, 1, 1])
    opt.point_size = 2.0

    vis.run()
    vis.destroy_window()


if __name__ == "__main__":
    main()

