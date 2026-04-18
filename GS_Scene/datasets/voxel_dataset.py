"""Voxel dataset for occupancy-centric driving scene generation.

Data Layout
-----------
All 2D supervision data follows the ``CAM_XXX/<basename>.ext`` convention.
The loader auto-detects an optional ``samples/`` sub-directory::

    nuscenes/samples/CAM_XXX/<basename>.jpg                    # RGB   1600x900
    nuscenes_semantic/[samples/]CAM_XXX/<basename>_newmask.bin # uint8  1600x900
    lidar_depth/CAM_XXX/<basename>.npz                         # float32 1600x900  key='depth'
    nuscenes_normal_448_784/[samples/]CAM_XXX/<basename>.npy   # float16 3x448x784 (.npy or .npz key='normal')

BEV layout must point to the split-specific directory::

    bev_layout/2hz_200_200_16/train/{token}.npz   # --layout_root for training
    bev_layout/2hz_200_200_16/val/{token}.npz     # --layout_root for validation

Semantic Mask Encoding (``_newmask.bin``, cf. ``merge_in_place.py``)
--------------------------------------------------------------------
======  ================================
Value   Meaning
======  ================================
0       ignore / background
1-16    static semantic class (NuScenes)
101-116 dynamic class  (id + 100)
255     sky
======  ================================

Working resolution: **448 x 784** (H x W).

References
----------
- VolSplat  <https://github.com/Inception-3D/VolSplat>
- EmerNeRF  <https://github.com/NVlabs/EmerNeRF>
- StreetGaussians <https://github.com/zju3dv/street_gaussians>
- SparseOcc <https://github.com/MCG-NJU/SparseOcc>
- GaussianFormer <https://github.com/huang-yh/GaussianFormer>
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Any, Final, Sequence

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from PIL import Image
from pyquaternion import Quaternion
from torch import Tensor
from torch.utils.data import Dataset
from torchvision import transforms

__all__ = [
    "VoxelDataset",
    "voxel_collate_fn",
    "replace_occ_grid_with_bev",
    "load_occ_layout",
]

logger = logging.getLogger(__name__)

# =====================================================================
# Constants
# =====================================================================

# Semantic mask encoding (aligned with merge_in_place.py)
_SKY_ID: Final[int] = 255
_DYNAMIC_OFFSET: Final[int] = 100

# Original sensor resolutions
_SRC_H: Final[int] = 900
_SRC_W: Final[int] = 1600

# Dense normal original resolution
_DENSE_H: Final[int] = 448
_DENSE_W: Final[int] = 784

# NuScenes 6-camera rig (canonical order)
_DEFAULT_CAMS: Final[tuple[str, ...]] = (
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_FRONT_LEFT",
)

# Keys eligible for optional supervision collation
_SUPERVISION_KEYS: Final[tuple[str, ...]] = (
    "lidar_depth",
    "sky_mask",
    "dynamic_mask",
    "sem_mask_2d",
    "rgb_static_valid_mask",
    "dense_normal",
    "occ_proj_mask",
)

_SPARSE_OPTIONAL_KEYS: Final[tuple[str, ...]] = (
    "surface_mask_camera_3d",
    "surface_mask_lidar_3d",
    "surface_valid_mask_3d",
)

_DYNAMIC_NAMES: Final[set[str]] = {
    "car",
    "truck",
    "bus",
    "trailer",
    "construction_vehicle",
    "pedestrian",
    "bicycle",
    "motorcycle",
}


# =====================================================================
# Pure helper functions (stateless, independently testable)
# =====================================================================


def _load_npz_array(
    path: Path,
    key: str,
    dtype: type,
    *,
    expected_shape: tuple[int, ...] | None = None,
) -> np.ndarray:
    """Load a single array from an ``.npz`` file with strict validation.

    Parameters
    ----------
    path
        ``.npz`` file path.
    key
        Array key inside the archive.
    dtype
        Target NumPy dtype (cast after loading).
    expected_shape
        If given, the loaded array must match exactly.

    Raises
    ------
    FileNotFoundError
        *path* does not exist.
    KeyError
        *key* is absent.
    ValueError
        Shape mismatch.
    """
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    with np.load(str(path)) as npz:
        if key not in npz:
            raise KeyError(
                f"Key '{key}' missing in {path}; available: {list(npz.keys())}"
            )
        arr: np.ndarray = npz[key].astype(dtype)
    if expected_shape is not None and arr.shape != expected_shape:
        raise ValueError(
            f"Shape mismatch in {path}['{key}']: "
            f"got {arr.shape}, expected {expected_shape}"
        )
    return arr


def _decode_semantic_mask(
    raw: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode a raw uint8 semantic mask into ``(sky, dynamic, sem_clean)``.

    Encoding is symmetric with ``merge_in_place.py``::

        255      -> sky
        101-116  -> dynamic  (raw_id - 100 = semantic id)
        1-16     -> static
        0        -> ignore

    Returns
    -------
    sky : ndarray[float32]
        Binary mask (1.0 = sky pixel).
    dynamic : ndarray[float32]
        Binary mask (1.0 = dynamic object pixel).
    sem_clean : ndarray[int64]
        Cleaned semantic IDs in ``[0, 16]``.
    """
    sky = (raw == _SKY_ID).astype(np.float32)
    dyn_px = (raw >= _DYNAMIC_OFFSET + 1) & (raw <= _DYNAMIC_OFFSET + 16)
    dynamic = dyn_px.astype(np.float32)

    sem_clean = raw.copy()
    sem_clean[dyn_px] -= _DYNAMIC_OFFSET
    sem_clean[raw == _SKY_ID] = 0
    return sky, dynamic, sem_clean.astype(np.int64)


def _resize_nearest(arr: np.ndarray, target_wh: tuple[int, int]) -> np.ndarray:
    """Resize a 2-D array using ``INTER_NEAREST`` (preserves discrete values)."""
    return cv2.resize(arr, target_wh, interpolation=cv2.INTER_NEAREST)


def _yaw_to_rotmat_z(yaw: float) -> np.ndarray:
    c = np.cos(yaw)
    s = np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)


def _boxes_to_corners_lidar(boxes: np.ndarray) -> np.ndarray:
    """Convert [N,7] boxes (x,y,z,dx,dy,dz,yaw) to corners [N,8,3] in lidar frame."""
    if boxes.ndim != 2 or boxes.shape[1] != 7:
        raise ValueError(f"gt_boxes must be [N,7], got {boxes.shape}")
    n = boxes.shape[0]
    corners = np.zeros((n, 8, 3), dtype=np.float32)
    for i in range(n):
        x, y, z, dx, dy, dz, yaw = boxes[i].astype(np.float32)
        hx, hy, hz = dx / 2.0, dy / 2.0, dz / 2.0
        local = np.array(
            [
                [hx, hy, hz],
                [hx, -hy, hz],
                [-hx, -hy, hz],
                [-hx, hy, hz],
                [hx, hy, -hz],
                [hx, -hy, -hz],
                [-hx, -hy, -hz],
                [-hx, hy, -hz],
            ],
            dtype=np.float32,
        )
        R = _yaw_to_rotmat_z(float(yaw))
        corners[i] = local @ R.T + np.array([x, y, z], dtype=np.float32)
    return corners


def _dynamic_mask_from_gt_boxes(
    info: dict[str, Any],
    cam_info: dict[str, Any],
    target_hw: tuple[int, int],
    scale_x: float,
    scale_y: float,
    vel_thresh: float,
) -> np.ndarray:
    """Build dynamic mask from gt_boxes + gt_velocity + camera geometry.

    Steps:
    1) keep dynamic semantic classes
    2) keep boxes with planar speed > vel_thresh
    3) project 3D box corners to image and fill 2D bbox
    """
    h, w = target_hw
    out = np.zeros((h, w), dtype=np.float32)

    gt_boxes = np.asarray(info["gt_boxes"], dtype=np.float32)      # [N,7]
    gt_vel = np.asarray(info["gt_velocity"], dtype=np.float32)     # [N,2]
    gt_names = np.asarray(info["gt_names"])
    if gt_boxes.shape[0] != gt_vel.shape[0] or gt_boxes.shape[0] != gt_names.shape[0]:
        raise ValueError(
            "gt_boxes/gt_velocity/gt_names length mismatch: "
            f"{gt_boxes.shape[0]} vs {gt_vel.shape[0]} vs {gt_names.shape[0]}"
        )

    # Dynamic-class + moving-speed filtering
    speeds = np.linalg.norm(gt_vel, axis=1)
    is_dyn_name = np.array([str(n) in _DYNAMIC_NAMES for n in gt_names], dtype=bool)
    keep = is_dyn_name & np.isfinite(speeds) & (speeds > vel_thresh)
    if not keep.any():
        return out

    boxes_keep = gt_boxes[keep]
    corners_lidar = _boxes_to_corners_lidar(boxes_keep)            # [M,8,3]

    # lidar -> ego
    R_l2e = Quaternion(info["lidar2ego_rotation"]).rotation_matrix.astype(np.float32)
    t_l2e = np.asarray(info["lidar2ego_translation"], dtype=np.float32)
    corners_ego = corners_lidar @ R_l2e.T + t_l2e[None, None, :]

    # ego -> camera (inverse of sensor2ego)
    R_c2e = Quaternion(cam_info["sensor2ego_rotation"]).rotation_matrix.astype(np.float32)
    t_c2e = np.asarray(cam_info["sensor2ego_translation"], dtype=np.float32)
    R_e2c = R_c2e.T
    t_e2c = -R_c2e.T @ t_c2e
    corners_cam = corners_ego @ R_e2c.T + t_e2c[None, None, :]

    # Scaled intrinsics to target resolution
    K = np.eye(3, dtype=np.float32)
    K[:3, :3] = np.asarray(cam_info["cam_intrinsic"], dtype=np.float32)
    K[0, :] *= scale_x
    K[1, :] *= scale_y

    for i in range(corners_cam.shape[0]):
        pts = corners_cam[i]
        z = pts[:, 2]
        valid = z > 1e-3
        if valid.sum() < 4:
            continue
        ptsv = pts[valid]
        uv = (ptsv @ K[:3, :3].T)
        uv[:, 0] /= uv[:, 2]
        uv[:, 1] /= uv[:, 2]
        x0 = int(np.floor(np.clip(np.min(uv[:, 0]), 0, w - 1)))
        x1 = int(np.ceil(np.clip(np.max(uv[:, 0]), 0, w - 1)))
        y0 = int(np.floor(np.clip(np.min(uv[:, 1]), 0, h - 1)))
        y1 = int(np.ceil(np.clip(np.max(uv[:, 1]), 0, h - 1)))
        if x1 <= x0 or y1 <= y0:
            continue
        out[y0 : y1 + 1, x0 : x1 + 1] = 1.0

    return out


def classify_surface_voxels(
    sem_grid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Semantic-aware tri-level voxel classification via 6-connected convolution.

    Classifies every occupied voxel into one of three levels:

    - **Geometric surface** (level 2): at least one of 6 face-adjacent
      neighbours is empty (semantic id 0).
    - **Semantic boundary** (level 1): all 6 neighbours are occupied but
      at least one carries a *different* semantic label.
    - **Deep internal** (level 0): all 6 neighbours are occupied with the
      *same* semantic label — redundant for rendering.

    Only levels 1 and 2 (surface voxels) are kept for downstream
    Gaussian prediction; level 0 is dropped.

    Parameters
    ----------
    sem_grid : np.ndarray
        ``[X, Y, Z]`` int64 semantic occupancy grid.  ``0`` = empty.

    Returns
    -------
    surface_coords : np.ndarray
        ``[N_surface, 3]`` int32 coordinates of surface voxels.
    surface_labels : np.ndarray
        ``[N_surface]`` int64 semantic labels of surface voxels.
    surface_types : np.ndarray
        ``[N_surface]`` uint8 voxel type.
        ``2`` = geometric surface, ``1`` = semantic boundary.
    """
    X, Y, Z = sem_grid.shape

    occupied = (sem_grid != 0).astype(np.float32)
    occ_t = rearrange(torch.from_numpy(occupied), "x y z -> 1 1 x y z")

    # 6-connected face-neighbour counting kernel
    kernel_6 = torch.zeros(1, 1, 3, 3, 3)
    kernel_6[0, 0, 1, 1, 0] = 1  # -Z
    kernel_6[0, 0, 1, 1, 2] = 1  # +Z
    kernel_6[0, 0, 1, 0, 1] = 1  # -Y
    kernel_6[0, 0, 1, 2, 1] = 1  # +Y
    kernel_6[0, 0, 0, 1, 1] = 1  # -X
    kernel_6[0, 0, 2, 1, 1] = 1  # +X

    neighbor_count = F.conv3d(occ_t, kernel_6, padding=1)  # [1,1,X,Y,Z]
    neighbor_count = rearrange(neighbor_count, "1 1 x y z -> x y z").numpy()

    occ_mask = sem_grid != 0
    geo_surface = occ_mask & (neighbor_count < 6)

    fully_surrounded = occ_mask & (neighbor_count >= 6)

    sem_boundary = np.zeros_like(occ_mask)
    if fully_surrounded.any():
        sem_t = rearrange(
            torch.from_numpy(sem_grid.astype(np.float32)),
            "x y z -> 1 1 x y z",
        )
        offsets = [
            (1, 1, 0), (1, 1, 2), (1, 0, 1),
            (1, 2, 1), (0, 1, 1), (2, 1, 1),
        ]
        for ox, oy, oz in offsets:
            shifted = torch.zeros_like(sem_t)
            # Crop the source region, paste into the shifted target
            sx = slice(max(0, ox - 1), min(X, X + ox - 1))
            sy = slice(max(0, oy - 1), min(Y, Y + oy - 1))
            sz = slice(max(0, oz - 1), min(Z, Z + oz - 1))
            dx = slice(max(0, 1 - ox), min(X, X + 1 - ox))
            dy = slice(max(0, 1 - oy), min(Y, Y + 1 - oy))
            dz = slice(max(0, 1 - oz), min(Z, Z + 1 - oz))
            shifted[0, 0, dx, dy, dz] = sem_t[0, 0, sx, sy, sz]
            diff = rearrange(sem_t != shifted, "1 1 x y z -> x y z").numpy() & fully_surrounded
            sem_boundary |= diff

    surface_mask = geo_surface | sem_boundary

    type_grid = np.zeros_like(sem_grid, dtype=np.uint8)
    type_grid[geo_surface] = 2
    type_grid[sem_boundary] = 1

    surface_coords = np.stack(np.nonzero(surface_mask), axis=1).astype(np.int32)
    surface_labels = sem_grid[surface_mask].astype(np.int64)
    surface_types = type_grid[surface_mask]

    return surface_coords, surface_labels, surface_types


def _derive_base_name(cam_info: dict, data_root: Path) -> tuple[str, Path]:
    """Extract image *base_name* and full file path from camera metadata.

    Parameters
    ----------
    cam_info
        Camera information dict (must contain ``data_path``).
    data_root
        Root data directory (e.g. ``data/nuscenes``).

    Returns
    -------
    (base_name, img_path)
        ``base_name`` example: ``"n008-…__CAM_FRONT__1526915243012465"``
    """
    rel_path: str = cam_info.get("data_path", "")
    if not rel_path:
        raise ValueError(
            f"Camera missing 'data_path'. Keys: {list(cam_info.keys())}"
        )
    if rel_path.startswith("./"):
        rel_path = rel_path[2:]
    if "samples/" in rel_path:
        rel_path = "samples/" + rel_path.split("samples/")[-1]
    rel_path = rel_path.lstrip("/")
    img_path = data_root / rel_path
    base_name = Path(rel_path).stem
    return base_name, img_path


# =====================================================================
# BEV / Occupancy helpers
# =====================================================================


def replace_occ_grid_with_bev(
    input_occ: np.ndarray,
    bevlayout: np.ndarray,
    driva_area_idx: int = 11,
    bev_replace_idx: Sequence[int] = (1, 5, 6),
    occ_replace_new_idx: Sequence[int] = (17, 18, 19),
) -> np.ndarray:
    """Fuse fine-grained BEV semantics into the 3D occupancy grid.

    Coordinate convention::

        input_occ  : [X, Y, Z] = [200, 200, 16]
        bevlayout  : [C, H=X, W=Y] = [18, 200, 200]

    The inner replacement loop is fully vectorised (no Python loop over Z).
    """
    # Erode road / lane dividers to suppress noisy boundaries
    road_div = cv2.erode(
        bevlayout[5].astype(np.uint8), np.ones((2, 2), np.uint8),
    ).astype(bool)
    lane_div = cv2.erode(
        bevlayout[6].astype(np.uint8), np.ones((2, 2), np.uint8),
    ).astype(bool)

    bevlayout = bevlayout.copy()
    bevlayout[5] = road_div
    bevlayout[6] = lane_div

    output_occ = input_occ.copy()
    for bev_idx, new_idx in zip(bev_replace_idx, occ_replace_new_idx):
        bev_mask = bevlayout[bev_idx] == 1
        if not bev_mask.any():
            continue
        x_idx, y_idx = np.nonzero(bev_mask)
        z_data = input_occ[x_idx, y_idx, :]  # [N_pts, Z]
        # Vectorised: find all (point, z) pairs where road exists
        rows, z_cols = np.where(z_data == driva_area_idx)
        if rows.size > 0:
            output_occ[x_idx[rows], y_idx[rows], z_cols] = new_idx

    return output_occ


def load_occ_layout(layout_path: str | Path) -> np.ndarray:
    """Load a BEV layout array from ``.npz``.

    Tries keys ``bev_map`` -> ``arr_0`` -> first available key.
    """
    with np.load(
        str(layout_path), allow_pickle=True, encoding="bytes",
    ) as npz:
        for key in ("bev_map", "arr_0"):
            if key in npz:
                return np.array(npz[key])
        available = list(npz.keys())
        if available:
            return np.array(npz[available[0]])
    raise ValueError(f"No valid array in {layout_path}")


def _build_collated_timestamps(
    timestamps_us: Tensor,
) -> tuple[Tensor, Tensor]:
    """Build physical-time and DGGT-style normalized timestamps.

    Args:
        timestamps_us: ``[B, T]`` int64 microsecond timestamps.

    Returns:
        ``timestamps_rel_sec`` and ``timestamps_dggt`` both with shape ``[B, T]``.
    """
    timestamps_rel_sec = (
        timestamps_us - timestamps_us[:, :1]
    ).to(torch.float32) / 1_000_000.0

    if timestamps_us.shape[1] <= 1:
        timestamps_dggt = torch.zeros_like(timestamps_rel_sec)
        return timestamps_rel_sec, timestamps_dggt

    span_us = (
        timestamps_us[:, -1:] - timestamps_us[:, :1]
    ).to(torch.float32).clamp_min(1.0)
    timestamps_dggt = (
        (timestamps_us - timestamps_us[:, :1]).to(torch.float32)
        / span_us
        * (float(timestamps_us.shape[1]) / 4.0)
    )
    return timestamps_rel_sec, timestamps_dggt


# =====================================================================
# Dataset
# =====================================================================


class VoxelDataset(Dataset):
    """Multi-modal voxel dataset for occupancy-centric scene generation.

    Loads 3D voxel labels, BEV layouts, multi-view images, and optional
    2D supervision signals (sparse LiDAR depth, semantic masks, dense
    normals).  All 2D data is resized to ``self.resize`` (H, W) at load
    time.

    Parameters
    ----------
    data_root : str | Path
        nuScenes data root (e.g. ``data/nuscenes``).
    info_pkl : str | Path
        Pickle file with scene metadata.
    voxel_root : str | Path
        Root directory for 3D voxel ``labels.npz`` files.
    layout_root : str | Path | None
        BEV layout root.  Required for Deep Fusion.
    semantic_mask_root : str | Path | None
        2D semantic mask root (``CAM_XXX/<basename>_newmask.bin``).
    lidar_depth_root : str | Path | None
        Sparse LiDAR depth root (``CAM_XXX/<basename>.npz``, key ``depth``).
    dense_normal_root : str | Path | None
        Dense normal root (``CAM_XXX/<basename>.npz``, key ``normal``).
    split : str
        ``'train'``, ``'val'``, or ``'test'``.
    Tframe : int
        Temporal sequence length.
    sample_stride : int
        Stride between sampled frames.
    times : int
        Repetition factor per scene.
    random_sample : bool
        Random temporal sampling (train) vs deterministic (val/test).
    resize : tuple[int, int]
        Target resolution ``(H, W)``.  Default ``(448, 784)``.
    cams : list[str] | None
        Camera names.  Default: all 6 NuScenes cameras.
    dynamic_mask_source : str
        Online dynamic mask generation strategy:

        * ``'gt_box_velocity'`` *(default / rough)*: project 3D GT boxes
          filtered by ``movable_class ∧ speed > dynamic_vel_thresh`` onto each
          image plane.  Requires only the PKL file — no extra files on disk.
        * ``'hybrid_intersection'`` *(fine)*: ``gt_box_velocity`` result
          **intersected** with the SegFormer-decoded movable pixels from
          ``_newmask.bin``.  Requires ``semantic_mask_root``.
    dynamic_vel_thresh : float
        Speed threshold (m/s) for the ``gt_box_velocity`` / ``hybrid_intersection``
        filter.  Boxes with ``‖v_xy‖ ≤ thresh`` are treated as static.
    """

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def __init__(
        self,
        data_root: str | Path,
        info_pkl: str | Path,
        voxel_root: str | Path,
        layout_root: str | Path | None = None,
        semantic_mask_root: str | Path | None = None,
        lidar_depth_root: str | Path | None = None,
        dense_normal_root: str | Path | None = None,
        split: str = "train",
        Tframe: int = 1,
        sample_stride: int = 1,
        times: int = 1,
        random_sample: bool = True,
        resize: tuple[int, int] = (448, 784),
        cams: list[str] | None = None,
        dynamic_mask_source: str = "gt_box_velocity",
        dynamic_vel_thresh: float = 0.3,
    ) -> None:
        super().__init__()

        # --- Mandatory paths: convert & validate immediately ---
        self.data_root = Path(data_root)
        self.voxel_root = Path(voxel_root)
        info_pkl_path = Path(info_pkl)

        if not self.data_root.is_dir():
            raise FileNotFoundError(f"data_root not found: {self.data_root}")
        if not self.voxel_root.is_dir():
            raise FileNotFoundError(f"voxel_root not found: {self.voxel_root}")
        if not info_pkl_path.is_file():
            raise FileNotFoundError(f"info_pkl not found: {info_pkl_path}")

        # --- Optional paths: convert & validate ---
        self.layout_root = self._validate_optional_dir(
            layout_root, "layout_root",
        )
        self.semantic_mask_root = self._validate_optional_dir(
            semantic_mask_root, "semantic_mask_root",
        )
        self.lidar_depth_root = self._validate_optional_dir(
            lidar_depth_root, "lidar_depth_root",
        )
        self.dense_normal_root = self._validate_optional_dir(
            dense_normal_root, "dense_normal_root",
        )

        # --- Configuration ---
        self.split = split
        self.Tframe = Tframe
        self.sample_stride = sample_stride
        self.times = times
        self.random_sample = random_sample
        self.resize = resize
        self.cams: tuple[str, ...] = (
            tuple(cams) if cams is not None else _DEFAULT_CAMS
        )
        self.dynamic_mask_source = dynamic_mask_source
        self.dynamic_vel_thresh = dynamic_vel_thresh

        # "gt_box_velocity"  → rough: 3D box projection + speed > τ  (no external files needed)
        # "hybrid_intersection" → fine: rough ∩ SegFormer-decoded movable pixels
        #   requires semantic_mask_root (_newmask.bin) to be present.
        _VALID_DYN_SOURCES = {"gt_box_velocity", "hybrid_intersection"}
        if self.dynamic_mask_source not in _VALID_DYN_SOURCES:
            raise ValueError(
                f"Unsupported dynamic_mask_source={self.dynamic_mask_source!r}. "
                f"Expected one of {_VALID_DYN_SOURCES}"
            )
        if (
            self.dynamic_mask_source == "hybrid_intersection"
            and self.semantic_mask_root is None
        ):
            raise ValueError(
                "dynamic_mask_source='hybrid_intersection' requires semantic_mask_root "
                "(SegFormer-decoded _newmask.bin). "
                "Use 'gt_box_velocity' for rough-only generation without semantic masks."
            )

        # --- Image transform: resize -> [0, 1] tensor ---
        self._img_transform = transforms.Compose([
            transforms.Resize(resize),
            transforms.ToTensor(),
        ])

        # --- Load PKL scene metadata ---
        self.scene_infos, self.scene_names, self.scene_lens = (
            self._load_infos(info_pkl_path)
        )

    # ------------------------------------------------------------------
    # Init helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_optional_dir(
        path: str | Path | None, name: str,
    ) -> Path | None:
        """Convert to ``Path`` and assert directory exists, or return ``None``."""
        if path is None:
            return None
        p = Path(path)
        if not p.is_dir():
            raise FileNotFoundError(f"{name} not found: {p}")
        return p

    # ------------------------------------------------------------------
    # Data loading helpers
    # ------------------------------------------------------------------

    def _load_occ_render_mask(
        self,
        token: str,
        cam_name: str,
        base_name: str,
        cam_idx: int,
        target_hw: tuple[int, int],
    ) -> Tensor:
        """Load offline Occ→image projection mask and resize to target resolution.

        Supported layouts:
            1) self.data_root / "occ_visible_mask" / CAM_XXX / <base_name>.npz
               (key: ``mask``)
            2) self.data_root / "occ_render_map" / split / token / "occ_masks.npz"
               (legacy packed format, keys ``arr_0, arr_1, ...``)

        Returns
        -------
        Tensor
            Float tensor with shape ``[1, H, W]`` in {0.0, 1.0}. If the file is
            missing or unreadable, returns an all-ones mask.
        """
        h, w = target_hw
        fallback = torch.ones((1, h, w), dtype=torch.float32)
        try:
            direct_paths = (
                self.data_root / "occ_visible_mask" / cam_name / f"{base_name}.npz",
                self.data_root / "occ_visible_mask" / "samples" / cam_name / f"{base_name}.npz",
            )
            for occ_npz in direct_paths:
                if not occ_npz.exists():
                    continue
                with np.load(str(occ_npz)) as npz:
                    if "mask" not in npz:
                        continue
                    arr = np.asarray(npz["mask"])
                if arr.ndim != 2:
                    continue
                arr01 = (arr > 0).astype(np.float32)
                mask = torch.from_numpy(arr01).unsqueeze(0)
                if mask.shape[-2:] != (h, w):
                    mask = F.interpolate(
                        mask.unsqueeze(0),
                        size=(h, w),
                        mode="nearest",
                    ).squeeze(0)
                return mask.float()

            legacy_npz = (
                self.data_root
                / "occ_render_map"
                / str(self.split)
                / str(token)
                / "occ_masks.npz"
            )
            if not legacy_npz.exists():
                return fallback
            with np.load(str(legacy_npz)) as npz:
                keys = list(npz.files)
                if cam_idx < 0 or cam_idx >= len(keys):
                    return fallback
                arr = np.asarray(npz[keys[cam_idx]])
            if arr.ndim != 2:
                return fallback
            arr01 = (arr > 0).astype(np.float32)
            mask = torch.from_numpy(arr01).unsqueeze(0)
            if mask.shape[-2:] != (h, w):
                mask = F.interpolate(
                    mask.unsqueeze(0),
                    size=(h, w),
                    mode="nearest",
                ).squeeze(0)
            return mask.float()
        except (OSError, ValueError, KeyError):
            return fallback

    def _load_dense_normal(
        self, cam_name: str, base_name: str, dtype: type,
    ) -> np.ndarray:
        """Load dense normal from ``.npz`` (key ``normal``) or ``.npy``.

        Searches in both ``root/CAM_XXX/`` and ``root/samples/CAM_XXX/``.
        """
        assert self.dense_normal_root is not None
        candidates = [
            (self.dense_normal_root / cam_name / f"{base_name}.npz", "npz"),
            (self.dense_normal_root / "samples" / cam_name / f"{base_name}.npz", "npz"),
            (self.dense_normal_root / cam_name / f"{base_name}.npy", "npy"),
            (self.dense_normal_root / "samples" / cam_name / f"{base_name}.npy", "npy"),
        ]
        for path, fmt in candidates:
            if not path.exists():
                continue
            if fmt == "npz":
                return _load_npz_array(path, key="normal", dtype=dtype)
            return np.load(str(path)).astype(dtype)
        tried = [str(p) for p, _ in candidates]
        raise FileNotFoundError(
            f"Dense normal not found for {cam_name}/{base_name}. "
            f"Tried: {tried}"
        )

    # ------------------------------------------------------------------
    # Dunder methods
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"split={self.split!r}, "
            f"scenes={len(self.scene_names)}, "
            f"frames={sum(self.scene_lens)}, "
            f"cams={len(self.cams)}, "
            f"resize={self.resize}, "
            f"Tframe={self.Tframe})"
        )

    def __len__(self) -> int:
        return len(self.scene_names) * self.times

    def __getitem__(self, idx: int) -> dict[str, Any]:
        scene_name, frame_indices = self._sample_sequence_indices(idx)
        frame_infos = [self.scene_infos[scene_name][i] for i in frame_indices]
        frames = [
            self._load_single_frame(info, scene_name) for info in frame_infos
        ]
        return {
            "scene_name": scene_name,
            "frames": frames,
            "tokens": [f["token"] for f in frame_infos],
            "timestamps_us": [int(f["timestamp"]) for f in frame_infos],
        }

    # ------------------------------------------------------------------
    # PKL parsing
    # ------------------------------------------------------------------

    def _load_infos(
        self, pkl_path: Path,
    ) -> tuple[dict[str, list[dict]], list[str], list[int]]:
        """Parse scene metadata from a pickle file."""
        logger.info("Loading infos from %s ...", pkl_path)
        with open(pkl_path, "rb") as fh:
            raw_infos = pickle.load(fh)["infos"]

        scene_infos: dict[str, list[dict]] = {}
        scene_names: list[str] = []
        scene_lens: list[int] = []

        if isinstance(raw_infos, dict):
            for scene_name, frames in raw_infos.items():
                frames.sort(key=lambda x: x["timestamp"])
                for f in frames:
                    f["scene_name"] = scene_name
                scene_infos[scene_name] = frames
                scene_names.append(scene_name)
                scene_lens.append(len(frames))

        elif isinstance(raw_infos, list):
            for frame in raw_infos:
                sn = frame.get(
                    "scene_name", frame.get("scene_token", "unknown"),
                )
                if sn not in scene_infos:
                    scene_infos[sn] = []
                    scene_names.append(sn)
                frame["scene_name"] = sn
                scene_infos[sn].append(frame)
            for sn in scene_names:
                scene_infos[sn].sort(key=lambda x: x["timestamp"])
                scene_lens.append(len(scene_infos[sn]))

        else:
            raise TypeError(f"Unsupported infos type: {type(raw_infos)}")

        logger.info(
            "Loaded %d frames across %d scenes (%s).",
            sum(scene_lens), len(scene_names), self.split,
        )
        return scene_infos, scene_names, scene_lens

    # ------------------------------------------------------------------
    # Temporal sampling
    # ------------------------------------------------------------------

    def _sample_sequence_indices(
        self, idx: int,
    ) -> tuple[str, list[int]]:
        """Sample a contiguous sub-sequence of frame indices."""
        scene_idx = idx % len(self.scene_names)
        scene_name = self.scene_names[scene_idx]
        scene_len = self.scene_lens[scene_idx]

        span = (self.Tframe - 1) * self.sample_stride + 1
        if scene_len < span:
            raise ValueError(
                f"Scene '{scene_name}' has {scene_len} frames but {span} "
                f"required (Tframe={self.Tframe}, stride={self.sample_stride})."
            )

        max_start = scene_len - span
        if self.split == "train" and self.random_sample:
            start = np.random.randint(0, max_start + 1)
        else:
            start = int(
                (idx // len(self.scene_names)) % max(1, max_start + 1),
            )

        indices = [start + i * self.sample_stride for i in range(self.Tframe)]
        return scene_name, [min(i, scene_len - 1) for i in indices]

    # ------------------------------------------------------------------
    # Per-frame loading
    # ------------------------------------------------------------------

    def _load_single_frame(
        self, info: dict, scene_name: str,
    ) -> dict[str, Any]:
        """Load one frame: 3D voxels + all configured 2D supervision.

        Returns
        -------
        dict
            Guaranteed keys:
                ``voxel_coords``    [N, 3]  int32
                ``sem_labels``      [N]     int64
                ``bev_map``         [18, 200, 200] float32
                ``token``           str
                ``gt_images``       [V, 3, H, W]   float32
                ``sensor2ego_mat``  [V, 4, 4]      float32
                ``intrinsics_mat``  [V, 3, 3]      float32
                ``ego2global_mat``  [4, 4]          float32

            Optional (present iff the corresponding ``*_root`` is configured):
                ``lidar_depth``     [V, 1, H, W]   float32
                ``sky_mask``        [V, H, W]       float32
                ``dynamic_mask``    [V, H, W]       float32
                ``sem_mask_2d``     [V, H, W]       int64
                ``dense_normal``    [V, 3, H, W]    float32
        """
        token: str = info["token"]
        target_h, target_w = self.resize
        target_wh = (target_w, target_h)  # cv2 uses (W, H)
        num_cams = len(self.cams)

        # ==============================================================
        # 1. 3D voxel labels
        # ==============================================================
        voxel_path = self.voxel_root / scene_name / token / "labels.npz"
        if not voxel_path.exists():
            voxel_path = self.voxel_root / f"{token}.npz"
        if not voxel_path.exists():
            raise FileNotFoundError(f"Voxel file not found: {voxel_path}")

        with np.load(
            str(voxel_path), allow_pickle=True, encoding="bytes",
        ) as vox:
            if "semantics" not in vox:
                raise KeyError(f"'semantics' not found in {voxel_path}")
            sem_grid: np.ndarray = vox["semantics"].astype(np.int64)
            mask_camera_grid = vox["mask_camera"].astype(np.bool_) if "mask_camera" in vox else None
            mask_lidar_grid = vox["mask_lidar"].astype(np.bool_) if "mask_lidar" in vox else None

        sem_grid[sem_grid == 17] = 0  # noise -> empty

        # ==============================================================
        # 2. BEV semantic fusion
        # ==============================================================
        if self.layout_root is None:
            raise ValueError(
                f"layout_root is required (token={token}). "
                "Deep Fusion needs BEV maps."
            )
        layout_path = self.layout_root / f"{token}.npz"
        if not layout_path.exists():
            raise FileNotFoundError(f"BEV layout not found: {layout_path}")

        bevlayout = load_occ_layout(layout_path)
        bev_t = torch.from_numpy(bevlayout.astype(np.float64))
        bev_t = torch.rot90(bev_t, k=3, dims=(1, 2))
        bev_np = bev_t.numpy()

        sem_grid = replace_occ_grid_with_bev(
            sem_grid, bev_np,
            driva_area_idx=11,
            bev_replace_idx=[1, 5, 6],
            occ_replace_new_idx=[17, 18, 19],
        )
        bev_tensor = bev_t.float()  # [18, 200, 200]

        # ==============================================================
        # 3. Semantic-aware surface voxel extraction
        # ==============================================================
        if not (sem_grid != 0).any():
            raise ValueError(f"All voxels empty in {voxel_path}")

        coords_np, labels_np, types_np = classify_surface_voxels(sem_grid)
        surface_mask_camera = None
        surface_mask_lidar = None
        surface_valid_mask = None
        if coords_np.shape[0] > 0:
            xyz = tuple(coords_np[:, i] for i in range(3))
            if mask_camera_grid is not None:
                surface_mask_camera = mask_camera_grid[xyz].astype(np.bool_)
            if mask_lidar_grid is not None:
                surface_mask_lidar = mask_lidar_grid[xyz].astype(np.bool_)
            if surface_mask_camera is not None and surface_mask_lidar is not None:
                surface_valid_mask = np.logical_and(surface_mask_camera, surface_mask_lidar)
            elif surface_mask_camera is not None:
                surface_valid_mask = surface_mask_camera
            elif surface_mask_lidar is not None:
                surface_valid_mask = surface_mask_lidar

        # ==============================================================
        # 4. Per-camera 2D data
        # ==============================================================
        gt_images: list[Tensor] = []
        lidar_depths: list[Tensor] = []
        sky_masks: list[Tensor] = []
        dynamic_masks: list[Tensor] = []
        sem_masks_2d: list[Tensor] = []
        dense_normals: list[Tensor] = []
        occ_proj_masks: list[Tensor] = []
        sensor2ego_mats: list[np.ndarray] = []
        intrinsics_mats: list[np.ndarray] = []

        for cam_idx, cam_name in enumerate(self.cams):
            cam_dict = info.get("cams", {})
            if cam_name not in cam_dict:
                raise KeyError(
                    f"Camera '{cam_name}' missing for token {token}. "
                    f"Available: {list(cam_dict.keys())}"
                )
            cam_info = cam_dict[cam_name]
            base_name, img_path = _derive_base_name(cam_info, self.data_root)
            sky_for_cam: np.ndarray | None = None
            dynamic_from_sem: np.ndarray | None = None

            # --- A. RGB image (1600x900 -> target) ---
            pil_img = Image.open(str(img_path)).convert("RGB")
            orig_w, orig_h = pil_img.size
            scale_x = target_w / orig_w
            scale_y = target_h / orig_h
            gt_images.append(self._img_transform(pil_img))  # [3, H, W]

            occ_proj_masks.append(
                self._load_occ_render_mask(
                    token=token,
                    cam_name=cam_name,
                    base_name=base_name,
                    cam_idx=cam_idx,
                    target_hw=(target_h, target_w),
                )
            )

            # --- B. Sparse LiDAR depth ---
            if self.lidar_depth_root is not None:
                depth_arr = _load_npz_array(
                    self.lidar_depth_root / cam_name / f"{base_name}.npz",
                    key="depth",
                    dtype=np.float32,
                    expected_shape=(_SRC_H, _SRC_W),
                )
                lidar_depths.append(
                    torch.from_numpy(_resize_nearest(depth_arr, target_wh)),
                )

            # --- C. 2D semantic mask ---
            if self.semantic_mask_root is not None:
                mask_path = (
                    self.semantic_mask_root / cam_name
                    / f"{base_name}_newmask.bin"
                )
                if not mask_path.exists():
                    mask_path = (
                        self.semantic_mask_root / "samples" / cam_name
                        / f"{base_name}_newmask.bin"
                    )
                if not mask_path.exists():
                    raise FileNotFoundError(
                        f"Semantic mask not found: {mask_path}",
                    )
                raw = np.fromfile(str(mask_path), dtype=np.uint8)
                if raw.size != _SRC_H * _SRC_W:
                    raise ValueError(
                        f"Mask size {raw.size} != {_SRC_H * _SRC_W} "
                        f"in {mask_path}"
                    )
                mask_2d = rearrange(raw, "(h w) -> h w", h=_SRC_H, w=_SRC_W)

                # Resize the raw uint8 mask ONCE, then decode.
                # INTER_NEAREST preserves exact values, so decoding
                # before or after resize is equivalent -- but this
                # is 3x fewer resize calls.
                if (target_h, target_w) != (_SRC_H, _SRC_W):
                    mask_2d = _resize_nearest(mask_2d, target_wh)

                sky, dynamic_from_sem, sem_clean = _decode_semantic_mask(mask_2d)
                sky_for_cam = sky
                sky_masks.append(torch.from_numpy(sky))
                sem_masks_2d.append(torch.from_numpy(sem_clean))

            # --- C2. Online dynamic mask (rough or fine) from 3D box projection ---
            # rough (gt_box_velocity):  movable_class ∧ speed > τ → projected 2D bbox
            # fine  (hybrid_intersection): rough ∩ SegFormer-decoded movable pixels
            dyn_from_box = _dynamic_mask_from_gt_boxes(
                info=info,
                cam_info=cam_info,
                target_hw=(target_h, target_w),
                scale_x=scale_x,
                scale_y=scale_y,
                vel_thresh=self.dynamic_vel_thresh,
            )
            if self.dynamic_mask_source == "hybrid_intersection":
                # dynamic_from_sem is guaranteed non-None here:
                # __init__ validates that hybrid_intersection requires semantic_mask_root,
                # and semantic_mask_root block above always sets dynamic_from_sem.
                dyn = dyn_from_box * dynamic_from_sem  # type: ignore[operator]
            else:
                dyn = dyn_from_box

            if sky_for_cam is not None:
                dyn = dyn * (1.0 - sky_for_cam)  # sky 永不计入动态监督
            dynamic_masks.append(torch.from_numpy(dyn))

            # --- D. Dense normals ---
            if self.dense_normal_root is not None:
                normal_arr = self._load_dense_normal(
                    cam_name, base_name, np.float32,
                )
                # Accept (3, H, W) or (H, W, 3); normalise to (3, H, W)
                if normal_arr.ndim != 3:
                    raise ValueError(
                        f"Dense normal ndim={normal_arr.ndim}, expected 3 "
                        f"for {cam_name}/{base_name}"
                    )
                if normal_arr.shape[2] == 3:
                    normal_arr = rearrange(normal_arr, "h w c -> c h w")
                elif normal_arr.shape[0] != 3:
                    raise ValueError(
                        f"Dense normal shape {normal_arr.shape} invalid; "
                        f"expected (3,H,W) or (H,W,3)."
                    )
                _, nh, nw = normal_arr.shape
                if (nh, nw) != (target_h, target_w):
                    # 支持从原始法线分辨率自动缩放到当前工作分辨率。
                    # 法线是连续向量场，使用双线性插值后再做单位化。
                    resized = np.stack(
                        [
                            cv2.resize(
                                normal_arr[c],
                                target_wh,
                                interpolation=cv2.INTER_LINEAR,
                            )
                            for c in range(3)
                        ],
                        axis=0,
                    )
                    norm = np.linalg.norm(resized, axis=0, keepdims=True)
                    normal_arr = resized / np.clip(norm, a_min=1e-6, a_max=None)
                dense_normals.append(torch.from_numpy(normal_arr))

            # --- E. Intrinsics (scaled for resize) ---
            for key_name in ("cam_intrinsic", "camera_intrinsics"):
                if key_name in cam_info:
                    intrinsic_raw = cam_info[key_name]
                    break
            else:
                raise KeyError(
                    f"Intrinsics not found for {cam_name}. "
                    f"Keys: {list(cam_info.keys())}"
                )
            K = np.eye(3, dtype=np.float32)
            K[:3, :3] = np.array(intrinsic_raw, dtype=np.float32)
            K[0, :] *= scale_x
            K[1, :] *= scale_y
            intrinsics_mats.append(K)

            # --- F. Sensor -> Ego ---
            S2E = np.eye(4, dtype=np.float32)
            S2E[:3, :3] = Quaternion(
                cam_info["sensor2ego_rotation"],
            ).rotation_matrix
            S2E[:3, 3] = np.array(cam_info["sensor2ego_translation"])
            sensor2ego_mats.append(S2E)

        # ==============================================================
        # 5. Ego -> Global
        # ==============================================================
        E2G = np.eye(4, dtype=np.float32)
        E2G[:3, :3] = Quaternion(info["ego2global_rotation"]).rotation_matrix
        E2G[:3, 3] = np.array(info["ego2global_translation"])

        # ==============================================================
        # 6. Assemble result
        # ==============================================================
        result: dict[str, Any] = {
            "voxel_coords":   torch.from_numpy(coords_np),                 # [N,3]
            "sem_labels":     torch.from_numpy(labels_np),                  # [N]
            "voxel_types":    torch.from_numpy(types_np),                   # [N] uint8
            "bev_map":        bev_tensor,                                   # [18,200,200]
            "token":          token,
            "timestamp_us":   torch.tensor(int(info["timestamp"]), dtype=torch.int64),
            "gt_images":      torch.stack(gt_images),                       # [V,3,H,W]
            "occ_proj_mask":  torch.stack(occ_proj_masks),                  # [V,1,H,W]
            "sensor2ego_mat": torch.from_numpy(np.stack(sensor2ego_mats)),  # [V,4,4]
            "intrinsics_mat": torch.from_numpy(np.stack(intrinsics_mats)),  # [V,3,3]
            "ego2global_mat": torch.from_numpy(E2G),                        # [4,4]
        }

        # Supervision signals: if a root is configured, data MUST be complete
        # for every camera.  Missing data = pipeline bug -> crash.
        if self.lidar_depth_root is not None:
            assert len(lidar_depths) == num_cams, (
                f"lidar_depths {len(lidar_depths)} != {num_cams} "
                f"for token {token}"
            )
            result["lidar_depth"] = rearrange(
                torch.stack(lidar_depths), "v h w -> v 1 h w"
            )

        if self.semantic_mask_root is not None:
            assert len(sky_masks) == num_cams, (
                f"sky_masks {len(sky_masks)} != {num_cams} for token {token}"
            )
            result["sky_mask"] = torch.stack(sky_masks)           # [V,H,W]
            result["sem_mask_2d"] = torch.stack(sem_masks_2d)     # [V,H,W]

        if len(dynamic_masks) > 0:
            assert len(dynamic_masks) == num_cams, (
                f"dynamic_masks {len(dynamic_masks)} != {num_cams} for token {token}"
            )
            result["dynamic_mask"] = torch.stack(dynamic_masks)   # [V,H,W]
            if "sky_mask" in result:
                result["rgb_static_valid_mask"] = (
                    (1.0 - result["dynamic_mask"].float())
                    * (1.0 - result["sky_mask"].float())
                )

        if self.dense_normal_root is not None:
            assert len(dense_normals) == num_cams, (
                f"dense_normals {len(dense_normals)} != {num_cams} "
                f"for token {token}"
            )
            result["dense_normal"] = torch.stack(dense_normals)   # [V,3,H,W]

        if surface_mask_camera is not None:
            result["surface_mask_camera_3d"] = torch.from_numpy(surface_mask_camera)
        if surface_mask_lidar is not None:
            result["surface_mask_lidar_3d"] = torch.from_numpy(surface_mask_lidar)
        if surface_valid_mask is not None:
            result["surface_valid_mask_3d"] = torch.from_numpy(surface_valid_mask)

        return result


# =====================================================================
# Collation
# =====================================================================


def voxel_collate_fn(batch_list: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate a list of samples into a sparse-voxel batch.

    Design principles (cf. VolSplat ``collation.py``):

    1. The key set of every frame must be identical (determined by the
       first sample's first frame).
    2. No first-frame sniffing or conditional fallback -- missing keys
       trigger an immediate ``KeyError``.
    3. Supervision-signal absence means a data-pipeline bug that must
       surface instantly.

    Returns
    -------
    dict
        ``coords``          [Total_N, 3]
        ``batch_idxs``      [Total_N]
        ``sem_labels``      [Total_N]
        ``bev_map``         [B*T, 18, 200, 200]
        ``gt_images``       [B, T, V, 3, H, W]
        ``sensor2ego_mat``  [B, T, V, 4, 4]
        ``intrinsics_mat``  [B, T, V, 3, 3]
        ``ego2global_mat``  [B, T, 4, 4]
        ``lidar_depth``     [B, T, V, 1, H, W]   *(if configured)*
        ``sky_mask``        [B, T, V, H, W]       *(if configured)*
        ``dynamic_mask``    [B, T, V, H, W]       *(if configured)*
        ``sem_mask_2d``     [B, T, V, H, W]       *(if configured)*
        ``dense_normal``    [B, T, V, 3, H, W]    *(if configured)*
        ``surface_*_3d``    [Total_N]             *(if present in labels.npz)*
        ``batch_size``      int
        ``seq_len``         int
        ``scene_names``     list[str]
        ``tokens``          list[list[str]]
        ``timestamps_us``   [B, T]
        ``timestamps_rel_sec`` [B, T]
        ``timestamps_dggt`` [B, T]
    """
    # Schema reference: key set of the first sample's first frame
    ref_keys: set[str] = set(batch_list[0]["frames"][0].keys())

    # --- Sparse voxel accumulators ---
    all_coords: list[Tensor] = []
    all_batch_idxs: list[Tensor] = []
    all_sem_labels: list[Tensor] = []
    all_voxel_types: list[Tensor] = []
    all_bev_maps: list[Tensor] = []
    sparse_optional_collectors: dict[str, list[Tensor]] = {
        k: [] for k in _SPARSE_OPTIONAL_KEYS if k in ref_keys
    }

    # --- Dense per-sample accumulators (stacked T -> B) ---
    all_gt_images: list[Tensor] = []
    all_sensor2ego: list[Tensor] = []
    all_intrinsics: list[Tensor] = []
    all_ego2global: list[Tensor] = []
    all_scene_names: list[str] = []
    all_tokens: list[list[str]] = []
    all_timestamps_us: list[Tensor] = []

    # Supervision: only collect keys present in ref_keys
    sup_collectors: dict[str, list[Tensor]] = {
        k: [] for k in _SUPERVISION_KEYS if k in ref_keys
    }

    for b_idx, sample in enumerate(batch_list):
        frames = sample["frames"]

        sample_imgs: list[Tensor] = []
        sample_s2e: list[Tensor] = []
        sample_K: list[Tensor] = []
        sample_e2g: list[Tensor] = []
        sample_sup: dict[str, list[Tensor]] = {
            k: [] for k in sup_collectors
        }

        for t_idx, frame in enumerate(frames):
            # --- Key-set consistency check ---
            frame_keys = set(frame.keys())
            missing = ref_keys - frame_keys
            if missing:
                raise KeyError(
                    f"Frame (b={b_idx}, t={t_idx}) missing keys {missing} "
                    f"present in (b=0, t=0). "
                    f"All frames must have identical key sets."
                )

            # Sparse voxels
            coords = frame["voxel_coords"]
            global_bi = b_idx * len(frames) + t_idx
            all_coords.append(coords)
            all_batch_idxs.append(
                torch.full((coords.shape[0],), global_bi, dtype=torch.int32),
            )
            all_sem_labels.append(frame["sem_labels"])
            all_voxel_types.append(frame["voxel_types"])
            all_bev_maps.append(frame["bev_map"])
            for k in sparse_optional_collectors:
                sparse_optional_collectors[k].append(frame[k])

            # Dense (mandatory)
            sample_imgs.append(frame["gt_images"])
            sample_s2e.append(frame["sensor2ego_mat"])
            sample_K.append(frame["intrinsics_mat"])
            sample_e2g.append(frame["ego2global_mat"])

            # Supervision (unconditional read; KeyError on absence)
            for k in sample_sup:
                sample_sup[k].append(frame[k])

        all_scene_names.append(sample["scene_name"])
        all_tokens.append(sample["tokens"])
        all_timestamps_us.append(
            torch.stack([frame["timestamp_us"] for frame in frames], dim=0)
        )

        all_gt_images.append(torch.stack(sample_imgs))
        all_sensor2ego.append(torch.stack(sample_s2e))
        all_intrinsics.append(torch.stack(sample_K))
        all_ego2global.append(torch.stack(sample_e2g))

        for k in sup_collectors:
            sup_collectors[k].append(torch.stack(sample_sup[k]))

    # --- Assemble result ---
    timestamps_us = torch.stack(all_timestamps_us, dim=0)
    timestamps_rel_sec, timestamps_dggt = _build_collated_timestamps(timestamps_us)

    result: dict[str, Any] = {
        "coords":         torch.cat(all_coords, dim=0),
        "batch_idxs":     torch.cat(all_batch_idxs, dim=0),
        "sem_labels":     torch.cat(all_sem_labels, dim=0),
        "voxel_types":    torch.cat(all_voxel_types, dim=0),
        "bev_map":        torch.stack(all_bev_maps, dim=0),
        "batch_size":     len(batch_list),
        "seq_len":        len(batch_list[0]["frames"]),
        "scene_names":    all_scene_names,
        "tokens":         all_tokens,
        "timestamps_us":  timestamps_us,
        "timestamps_rel_sec": timestamps_rel_sec,
        "timestamps_dggt": timestamps_dggt,
        "gt_images":      torch.stack(all_gt_images),
        "sensor2ego_mat": torch.stack(all_sensor2ego),
        "intrinsics_mat": torch.stack(all_intrinsics),
        "ego2global_mat": torch.stack(all_ego2global),
    }

    # Supervision signals: unconditional stack [B, T, ...]
    for k, tensors in sup_collectors.items():
        result[k] = torch.stack(tensors)
    for k, tensors in sparse_optional_collectors.items():
        result[k] = torch.cat(tensors, dim=0)

    return result
