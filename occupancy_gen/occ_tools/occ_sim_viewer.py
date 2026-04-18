"""
Interactive occupancy simulator:
- Build/load a static world map.
- Stream dynamic objects from GT occ (per-frame).
- Move ego pose with keyboard (x/y in ego coords).
- Render:
  * Open3D: 3D occupancy point cloud
  * OpenCV: 6-camera semantic/depth grid (gsplat or projection backend)
"""

from __future__ import annotations

import argparse
import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import open3d as o3d

from PIL import Image

from .occ_gt_utils import (
    EMPTY_LABEL_ID,
    GRID_SIZE,
    VOXEL_ORIGIN,
    VOXEL_SIZE,
    build_scene_static_map_from_pkl,
    load_occ_semantics,
    merge_scene_occ_with_static,
    merge_static_and_dynamic,
    select_scene_from_pkl,
    split_static_and_dynamic,
    voxel_indices_to_ego_points,
    _build_ego2global_from_info,  # type: ignore[attr-defined]
)

# 从 visualize_nuscenes_occupancy.py 导入渲染函数
from occupancy_gen.visualize_nuscenes_occupancy import (
    render_semantic_depth_cams_gsplat,
    render_semantic_depth_cams_proj,
    MayaviOccRenderer,
)

# 从 bev_enhance_global_occ.py 导入 BEV 增强函数
from .bev_enhance_global_occ import enhance_global_occ_with_bev


# MayaviOccRenderer 已移至 visualize_nuscenes_occupancy.py
# 保留别名以保持向后兼容
_MayaviOccRenderer = MayaviOccRenderer


@dataclass
class SimState:
    frame_idx: int = 0
    playing: bool = True
    ego_offset: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))  # (dx, dy, dz)
    step_xy: float = 0.5
    needs_update: bool = True
    quit: bool = False


def _apply_control_command(state: SimState, cmd: str) -> None:
    cmd = cmd.strip().lower()
    if not cmd:
        return
    if cmd in ("w", "up", "forward"):
        state.ego_offset[0] += state.step_xy
    elif cmd in ("s", "down", "backward"):
        state.ego_offset[0] -= state.step_xy
    elif cmd in ("a", "left"):
        state.ego_offset[1] += state.step_xy
    elif cmd in ("d", "right"):
        state.ego_offset[1] -= state.step_xy
    elif cmd in ("pause", "play", "toggle"):
        state.playing = not state.playing
    elif cmd in ("next", "n"):
        state.frame_idx += 1
    elif cmd in ("prev", "p"):
        state.frame_idx -= 1
    elif cmd in ("reset", "r"):
        state.ego_offset[:] = 0.0
    elif cmd in ("quit", "q", "exit"):
        state.quit = True
    else:
        parts = cmd.split()
        if parts[0] == "offset" and len(parts) >= 3:
            try:
                dx = float(parts[1])
                dy = float(parts[2])
                state.ego_offset[0] += dx
                state.ego_offset[1] += dy
            except ValueError:
                pass
        elif parts[0] == "set" and len(parts) >= 3:
            try:
                state.ego_offset[0] = float(parts[1])
                state.ego_offset[1] = float(parts[2])
            except ValueError:
                pass


def _poll_control_file(state: SimState, control_file: str, last_mtime: float) -> float:
    if not control_file:
        return last_mtime
    if not os.path.exists(control_file):
        return last_mtime
    mtime = os.path.getmtime(control_file)
    if mtime == last_mtime:
        return last_mtime
    try:
        with open(control_file, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f.readlines()]
        for line in lines:
            _apply_control_command(state, line)
    except Exception:
        return last_mtime

    # clear file to avoid reapplying the same commands
    try:
        with open(control_file, "w", encoding="utf-8") as f:
            f.write("")
    except Exception:
        pass

    state.needs_update = True
    return mtime


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interactive occupancy simulator (GT occ + gsplat render).")
    parser.add_argument("--imageset", type=str, required=True, help="path to pkl (imageset)")
    parser.add_argument("--gts-path", type=str, required=True, help="GT occ root (gts_path)")
    parser.add_argument("--scene-name", type=str, default=None, help="scene name, e.g. scene-0004 or 0004")
    parser.add_argument("--scene-index", type=int, default=None, help="scene index if scene-name not provided")
    parser.add_argument("--static-map", type=str, default=None, help="path to static map npz (optional)")
    parser.add_argument("--static-save", type=str, default=None, help="where to save auto-built static map (optional)")
    parser.add_argument("--start-frame", type=int, default=0, help="start frame index within scene")
    parser.add_argument("--fps", type=float, default=8.0, help="playback FPS for dynamic objects")
    parser.add_argument("--step-xy", type=float, default=0.5, help="movement step in meters")
    parser.add_argument("--keep-roll-pitch", action="store_true", help="do not flatten ego roll/pitch")
    parser.add_argument("--image-size", type=int, nargs=2, default=(512, 800), help="render image size (H W)")
    parser.add_argument("--occ-image-size", type=int, nargs=2, default=(320, 480), help="occ render image size (H W)")
    parser.add_argument("--downsample", type=int, default=1, help="point downsample factor for speed")
    parser.add_argument("--bg-black", action="store_true", help="use black background for Open3D")
    parser.add_argument("--no-o3d", action="store_true", help="disable Open3D window (use OpenCV only)")
    parser.add_argument(
        "--save-dir",
        type=str,
        default=None,
        help="if set, save composed frames to this folder and do not open OpenCV window",
    )
    parser.add_argument(
        "--control-file",
        type=str,
        default=None,
        help="optional text file for pose control commands (polled each update)",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=1,
        help="save every N updates when --save-dir is set",
    )
    parser.add_argument(
        "--render-backend",
        type=str,
        default="auto",
        choices=("auto", "gsplat", "proj"),
        help="camera render backend: gsplat (semantic+depth), proj (z-buffer projection), auto=try gsplat then proj",
    )
    parser.add_argument(
        "--occ-render",
        type=str,
        default="mayavi",
        choices=("mayavi", "none"),
        help="occupancy rendering backend for camera views",
    )
    parser.add_argument("--occ-view-angle", type=float, default=35.0, help="mayavi camera view angle")
    parser.add_argument("--occ-focal", type=float, default=0.0055, help="mayavi focal forward offset in ego coords")
    parser.add_argument("--occ-alpha", type=float, default=1.0, help="mayavi point opacity (0~1)")
    parser.add_argument("--occ-virtual-display", action="store_true", help="use pyvirtualdisplay for mayavi offscreen")
    parser.add_argument("--bev-layout-path", type=str, default=None, help="path to BEV layout directory (e.g., data/bev_layout/2hz_200_200_16/train)")
    parser.add_argument("--use-gsplat-colormap", action="store_true", help="use render_utils.py color mapping instead of default")
    return parser.parse_args()


def _load_static_map(
    imageset: str,
    gts_root: str,
    scene_key: str,
    static_map_path: str,
    allow_build: bool,
    flatten_roll_pitch: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    if not os.path.exists(static_map_path):
        if not allow_build:
            raise FileNotFoundError(static_map_path)
        print(f"[StaticMap] {static_map_path} not found. Building from GT...")
        static_map = build_scene_static_map_from_pkl(
            imageset_path=imageset,
            gts_root=gts_root,
            scene_name=scene_key,
            flatten_roll_pitch=flatten_roll_pitch,
        )
        save_dir = os.path.dirname(static_map_path)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        np.savez_compressed(
            static_map_path,
            semantics=static_map["semantics"],
            points_world=static_map["points_world"],
            labels=static_map["labels"],
            origin_world=static_map["origin_world"],
            scene_name=np.array(scene_key),
        )
        print(f"[StaticMap] Saved to {static_map_path}")
        return static_map["points_world"], static_map["labels"]

    npz = np.load(static_map_path)
    if "scene_name" in npz:
        stored_scene = str(npz["scene_name"])
        if stored_scene != scene_key:
            raise ValueError(
                f"static_map scene_name mismatch: npz has '{stored_scene}', "
                f"but current scene is '{scene_key}'."
            )
    elif scene_key not in os.path.basename(static_map_path):
        print(
            f"[Warning] static_map path '{static_map_path}' does not include scene '{scene_key}'. "
            "Please ensure they match."
        )

    if "points_world" in npz and "labels" in npz:
        return npz["points_world"].astype(np.float32), npz["labels"].astype(np.int64)

    if "semantics" in npz:
        semantics = npz["semantics"].astype(np.int64)
        origin = npz["origin_world"] if "origin_world" in npz else VOXEL_ORIGIN
        ix, iy, iz = np.nonzero(semantics != EMPTY_LABEL_ID)
        labels = semantics[ix, iy, iz]
        x = origin[0] + (ix + 0.5) * VOXEL_SIZE[0]
        y = origin[1] + (iy + 0.5) * VOXEL_SIZE[1]
        z = origin[2] + (iz + 0.5) * VOXEL_SIZE[2]
        points = np.stack([x, y, z], axis=-1).astype(np.float32)
        return points, labels

    raise KeyError(f"Unsupported static map format: keys={list(npz.keys())}")


def _ego2global_with_offset(base_ego2global: np.ndarray, ego_offset: np.ndarray) -> np.ndarray:
    ego2global = base_ego2global.copy()
    delta_world = ego2global[:3, :3] @ ego_offset.reshape(3, 1)
    ego2global[:3, 3] = ego2global[:3, 3] + delta_world[:, 0]
    return ego2global


def _world_to_ego(points_world: np.ndarray, ego2global: np.ndarray) -> np.ndarray:
    if points_world.size == 0:
        return points_world.reshape(0, 3)
    global2ego = np.linalg.inv(ego2global).astype(np.float32)
    pts_h = np.concatenate([points_world, np.ones((points_world.shape[0], 1), dtype=np.float32)], axis=1)
    pts_ego = (global2ego @ pts_h.T).T[:, :3]
    return pts_ego


def _filter_local(points_ego: np.ndarray, labels: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    min_b = VOXEL_ORIGIN
    max_b = VOXEL_ORIGIN + VOXEL_SIZE * GRID_SIZE
    mask = (
        (points_ego[:, 0] >= min_b[0]) & (points_ego[:, 0] <= max_b[0]) &
        (points_ego[:, 1] >= min_b[1]) & (points_ego[:, 1] <= max_b[1]) &
        (points_ego[:, 2] >= min_b[2]) & (points_ego[:, 2] <= max_b[2])
    )
    return points_ego[mask], labels[mask]


class _DynamicCache:
    def __init__(self, frame_infos: List[Dict], gts_root: str, scene_key: str, flatten_roll_pitch: bool):
        self._frame_infos = frame_infos
        self._gts_root = gts_root
        self._scene_key = scene_key
        self._flatten = flatten_roll_pitch
        self._cache: List[Optional[Tuple[np.ndarray, np.ndarray]]] = [None] * len(frame_infos)

    def get(self, idx: int) -> Tuple[np.ndarray, np.ndarray]:
        cached = self._cache[idx]
        if cached is not None:
            return cached
        info = self._frame_infos[idx]
        occ_sem = load_occ_semantics(self._gts_root, self._scene_key, info["token"])
        _, dynamic_occ = split_static_and_dynamic(occ_sem)
        ix, iy, iz = np.nonzero(dynamic_occ != EMPTY_LABEL_ID)
        if ix.size == 0:
            cached = (np.zeros((0, 3), dtype=np.float32), np.zeros((0,), dtype=np.int64))
            self._cache[idx] = cached
            return cached
        indices = np.stack([ix, iy, iz], axis=1)
        labels = dynamic_occ[ix, iy, iz]
        pts_ego = voxel_indices_to_ego_points(indices)
        ego2global = _build_ego2global_from_info(info, flatten_roll_pitch=self._flatten)
        pts_world = (ego2global[:3, :3] @ pts_ego.T).T + ego2global[:3, 3]
        cached = (pts_world.astype(np.float32), labels.astype(np.int64))
        self._cache[idx] = cached
        return cached


def _build_dynamic_cache(
    frame_infos: List[Dict],
    gts_root: str,
    scene_key: str,
    flatten_roll_pitch: bool,
) -> _DynamicCache:
    return _DynamicCache(frame_infos, gts_root, scene_key, flatten_roll_pitch)


# 渲染函数已移至 visualize_nuscenes_occupancy.py
# 使用别名以保持向后兼容
_render_cams_gsplat = render_semantic_depth_cams_gsplat
_render_cams_proj = render_semantic_depth_cams_proj


def _update_pointcloud(pcd: o3d.geometry.PointCloud, points: np.ndarray, labels: np.ndarray) -> None:
    if points.shape[0] == 0:
        pcd.points = o3d.utility.Vector3dVector(np.zeros((0, 3), dtype=np.float32))
        pcd.colors = o3d.utility.Vector3dVector(np.zeros((0, 3), dtype=np.float32))
        return

    # 确保 points 和 labels 长度一致（防止 VTK 数组大小不匹配错误）
    if points.shape[0] != labels.shape[0]:
        min_len = min(points.shape[0], labels.shape[0])
        points = points[:min_len]
        labels = labels[:min_len]
        print(
            f"[Warning] points ({points.shape[0]}) and labels ({labels.shape[0]}) "
            f"length mismatch, truncated to {min_len}"
        )

    # simple color: map labels to palette (使用 visualize_nuscenes_occupancy.py 中的颜色)
    from occupancy_gen.visualize_nuscenes_occupancy import semantic_to_color
    
    labels = labels.copy()
    labels[labels == EMPTY_LABEL_ID] = 0
    labels = np.clip(labels, 0, 19)  # 使用 0-19 范围（与 visualize_nuscenes_occupancy.py 一致）
    
    # 将语义 ID 转换为颜色（RGB，0-255），然后归一化到 0-1
    colors_rgb = semantic_to_color(labels.astype(np.int64))
    colors = (colors_rgb / 255.0).astype(np.float32)
    
    # 确保 colors 和 points 长度一致
    assert colors.shape[0] == points.shape[0], f"colors shape {colors.shape[0]} != points shape {points.shape[0]}"
    
    pcd.points = o3d.utility.Vector3dVector(points.astype(np.float32))
    pcd.colors = o3d.utility.Vector3dVector(colors.astype(np.float32))


def main() -> None:
    args = _parse_args()
    if args.render_backend == "gsplat":
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for gsplat rendering.")

    # Initialize Mayavi first to keep Qt in main thread.
    occ_renderer = None
    display = None
    if args.occ_render == "mayavi":
        if args.occ_virtual_display or not os.environ.get("DISPLAY"):
            try:
                from pyvirtualdisplay import Display

                display = Display(visible=False, size=(args.occ_image_size[1], args.occ_image_size[0]))
                display.start()
            except Exception as exc:
                print(f"[Mayavi] Failed to start virtual display: {exc}")
        try:
            occ_renderer = _MayaviOccRenderer(
                image_size=tuple(args.occ_image_size),
                bg_black=args.bg_black,
                view_angle=args.occ_view_angle,
                focal=args.occ_focal,
                opacity=args.occ_alpha,
                voxel_origin=VOXEL_ORIGIN,
                voxel_size=VOXEL_SIZE,
                grid_size=GRID_SIZE,
                empty_label_id=EMPTY_LABEL_ID,
            )
        except Exception as exc:
            print(f"[Mayavi] Init failed: {exc}. Occupancy camera views disabled.")
            occ_renderer = None

    scene_key, frame_infos = select_scene_from_pkl(
        imageset_path=args.imageset,
        scene_index=args.scene_index,
        scene_name=args.scene_name,
    )
    total_frames = len(frame_infos)
    start_frame = max(0, min(args.start_frame, total_frames - 1))

    if args.static_map:
        static_map_path = args.static_map
        allow_build = False
    else:
        static_map_path = args.static_save or f"./out/static_scene_{scene_key}.npz"
        allow_build = True

    static_pts_world, static_labels = _load_static_map(
        imageset=args.imageset,
        gts_root=args.gts_path,
        scene_key=scene_key,
        static_map_path=static_map_path,
        allow_build=allow_build,
        flatten_roll_pitch=not args.keep_roll_pitch,
    )
    
    # 加载静态地图的语义网格（如果存在）
    static_map_semantics = None
    if os.path.exists(static_map_path):
        static_npz = np.load(static_map_path)
        if "semantics" in static_npz:
            static_semantics = static_npz["semantics"].astype(np.int64)
            static_origin = static_npz.get("origin_world", VOXEL_ORIGIN)
            
            # 如果静态地图只有 semantics，需要提取 points_world 和 labels 供 merge_scene_occ_with_static 使用
            # 但 merge_scene_occ_with_static 期望的是世界坐标的点，而静态地图的 semantics 是在第一帧 LiDAR 坐标系下
            # 所以我们直接使用 semantics 进行合并，而不是通过 points_world
            # 但 merge_scene_occ_with_static 需要 points_world 和 labels，所以我们需要提供一个兼容的接口
            
            # 检查是否有 points_world 和 labels（旧格式）
            if "points_world" in static_npz and "labels" in static_npz:
                static_map_semantics = {
                    "semantics": static_semantics,
                    "origin_world": static_origin,
                    "points_world": static_npz["points_world"].astype(np.float32),
                    "labels": static_npz["labels"].astype(np.int64),
                }
            else:
                # 只有 semantics，需要从 semantics 中提取 points_world 和 labels（在第一帧 LiDAR 坐标系下）
                # 注意：这些点是在第一帧 LiDAR 坐标系下，不是世界坐标系
                # 但 merge_scene_occ_with_static 需要世界坐标，所以我们暂时只保存 semantics
                # 在合并时，我们需要特殊处理这种情况
                static_map_semantics = {
                    "semantics": static_semantics,
                    "origin_world": static_origin,
                }

    dyn_cache = _build_dynamic_cache(
        frame_infos=frame_infos,
        gts_root=args.gts_path,
        scene_key=scene_key,
        flatten_roll_pitch=not args.keep_roll_pitch,
    )
    
    # BEV layout 路径（如果提供了路径）
    # BEV layout 是按帧保存的，格式：{bev_layout_path}/{token}.npz
    bev_layout_base = args.bev_layout_path
    use_bev_enhancement = bev_layout_base is not None and os.path.exists(bev_layout_base)
    if use_bev_enhancement:
        print(f"[BEV] BEV enhancement enabled. Layout path: {bev_layout_base}")

    state = SimState(frame_idx=start_frame, playing=True, ego_offset=np.zeros(3, dtype=np.float32))
    state.step_xy = float(args.step_xy)

    vis = None
    pcd = None
    if not args.no_o3d:
        vis = o3d.visualization.VisualizerWithKeyCallback()
        if vis.create_window(window_name="Occupancy (Open3D)", width=1280, height=720):
            pcd = o3d.geometry.PointCloud()
            vis.add_geometry(pcd)
            axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=2.0, origin=[0, 0, 0])
            vis.add_geometry(axis)
            opt = vis.get_render_option()
            if opt is not None:
                opt.background_color = np.asarray([0, 0, 0]) if args.bg_black else np.asarray([1, 1, 1])
                opt.point_size = 2.0
        else:
            print("[Open3D] Failed to create window, falling back to OpenCV-only mode.")
            vis = None

    def _mark_update() -> None:
        state.needs_update = True

    def _cb_quit(vis_obj):
        state.quit = True
        return False

    def _cb_toggle_play(vis_obj):
        state.playing = not state.playing
        return False

    def _cb_reset(vis_obj):
        state.ego_offset[:] = 0.0
        _mark_update()
        return False

    def _cb_next(vis_obj):
        state.frame_idx = (state.frame_idx + 1) % total_frames
        _mark_update()
        return False

    def _cb_prev(vis_obj):
        state.frame_idx = (state.frame_idx - 1) % total_frames
        _mark_update()
        return False

    def _cb_forward(vis_obj):
        state.ego_offset[0] += state.step_xy
        _mark_update()
        return False

    def _cb_backward(vis_obj):
        state.ego_offset[0] -= state.step_xy
        _mark_update()
        return False

    def _cb_left(vis_obj):
        state.ego_offset[1] += state.step_xy
        _mark_update()
        return False

    def _cb_right(vis_obj):
        state.ego_offset[1] -= state.step_xy
        _mark_update()
        return False

    # Arrow keys (GLFW): UP=265, DOWN=264, LEFT=263, RIGHT=262
    if vis is not None:
        vis.register_key_callback(265, _cb_forward)
        vis.register_key_callback(264, _cb_backward)
        vis.register_key_callback(263, _cb_left)
        vis.register_key_callback(262, _cb_right)
        # WASD fallback
        vis.register_key_callback(ord("W"), _cb_forward)
        vis.register_key_callback(ord("S"), _cb_backward)
        vis.register_key_callback(ord("A"), _cb_left)
        vis.register_key_callback(ord("D"), _cb_right)
        # Controls
        vis.register_key_callback(ord(" "), _cb_toggle_play)
        vis.register_key_callback(ord("R"), _cb_reset)
        vis.register_key_callback(ord("N"), _cb_next)
        vis.register_key_callback(ord("P"), _cb_prev)
        vis.register_key_callback(ord("Q"), _cb_quit)
        vis.register_key_callback(256, _cb_quit)  # ESC

    last_t = time.time()
    img = None
    use_cv_window = args.save_dir is None
    cv2_mod = None
    if use_cv_window:
        import cv2 as cv2_mod  # local import to avoid Qt plugin in headless mode

        cv2_mod.namedWindow("Cameras (Semantic + Depth)", cv2_mod.WINDOW_NORMAL)
    save_dir = args.save_dir
    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
    save_every = max(1, int(args.save_every))
    save_counter = 0
    control_mtime = 0.0
    render_backend = args.render_backend
    if render_backend == "auto":
        try:
            import torch
            if not torch.cuda.is_available():
                render_backend = "proj"
        except ImportError:
            render_backend = "proj"

    while not state.quit:
        now = time.time()
        if state.playing and (now - last_t) >= 1.0 / max(args.fps, 1e-3):
            state.frame_idx = (state.frame_idx + 1) % total_frames
            state.needs_update = True
            last_t = now

        if args.control_file:
            control_mtime = _poll_control_file(state, args.control_file, control_mtime)

        if state.needs_update:
            info = frame_infos[state.frame_idx]
            base_ego2global = _build_ego2global_from_info(info, flatten_roll_pitch=not args.keep_roll_pitch)
            ego2global = _ego2global_with_offset(base_ego2global, state.ego_offset)

            # 1. 加载当前帧的语义网格
            occ_semantics = load_occ_semantics(args.gts_path, scene_key, info["token"])
            
            # 2. 如果有静态地图，先对全局 occ 应用 BEV 增强（如果提供了 BEV layout）
            # 注意：BEV 增强应该应用到全局 occ 中当前帧对应的位置，而不是当前帧的 occ
            enhanced_static_semantics = None
            if static_map_semantics is not None and "semantics" in static_map_semantics:
                static_sem = static_map_semantics["semantics"]
                static_origin = static_map_semantics.get("origin_world", VOXEL_ORIGIN)
                
                # 对全局 occ 应用 BEV 增强（在当前帧对应的位置）
                if use_bev_enhancement:
                    try:
                        enhanced_static_semantics = enhance_global_occ_with_bev(
                            global_occ_semantics=static_sem,
                            scene_origin_world=static_origin,
                            frame_token=info["token"],
                            ego2global=ego2global,
                            bev_layout_path=bev_layout_base,
                        )
                        # 更新 static_map_semantics 中的 semantics
                        static_map_semantics = static_map_semantics.copy()
                        static_map_semantics["semantics"] = enhanced_static_semantics
                    except Exception as exc:
                        print(f"[Warning] Failed to enhance global occ with BEV: {exc}")
                        enhanced_static_semantics = static_sem
                else:
                    enhanced_static_semantics = static_sem
            else:
                enhanced_static_semantics = None
            
            # 3. 合并静态和动态
            merged_semantics = None
            if static_map_semantics is not None:
                try:
                    # 如果静态地图有 points_world 和 labels，使用 merge_scene_occ_with_static
                    if "points_world" in static_map_semantics and "labels" in static_map_semantics:
                        merged_semantics = merge_scene_occ_with_static(
                            occ_semantics=occ_semantics,
                            static_map=static_map_semantics,
                            ego2global=ego2global,
                        )
                    elif "semantics" in static_map_semantics:
                        # 使用增强后的静态地图 semantics（已应用 BEV 增强）
                        static_sem = enhanced_static_semantics if enhanced_static_semantics is not None else static_map_semantics["semantics"]
                        static_origin = static_map_semantics.get("origin_world", VOXEL_ORIGIN)
                        
                        # 如果静态地图的 semantics 形状与当前帧相同，可以直接合并
                        # 但需要确保坐标系一致（都在当前帧 ego 坐标系下）
                        # 这里简化处理：如果形状相同，直接合并（假设已经在同一坐标系）
                        if static_sem.shape == occ_semantics.shape:
                            # 分离当前帧的静态和动态
                            static_occ_cur, dynamic_occ_cur = split_static_and_dynamic(occ_semantics)
                            # 合并静态部分（静态地图优先级更高，使用 np.maximum 保留非空值）
                            # 注意：这里假设 EMPTY_LABEL_ID=0，非空值都 > 0
                            static_merged = np.maximum(static_occ_cur, static_sem)
                            # 与动态部分合并（动态优先）
                            merged_semantics = static_merged.copy()
                            dyn_mask = dynamic_occ_cur != EMPTY_LABEL_ID
                            merged_semantics[dyn_mask] = dynamic_occ_cur[dyn_mask]
                        else:
                            # 形状不同，回退到使用 merge_scene_occ_with_static（需要 points_world）
                            # 从 semantics 提取 points_world 和 labels
                            ix, iy, iz = np.nonzero(static_sem != EMPTY_LABEL_ID)
                            if ix.size > 0:
                                labels = static_sem[ix, iy, iz]
                                # 这些点是在第一帧 LiDAR 坐标系下（origin_world）
                                x = static_origin[0] + (ix + 0.5) * VOXEL_SIZE[0]
                                y = static_origin[1] + (iy + 0.5) * VOXEL_SIZE[1]
                                z = static_origin[2] + (iz + 0.5) * VOXEL_SIZE[2]
                                pts_lidar0 = np.stack([x, y, z], axis=-1).astype(np.float32)
                                
                                # 转换到世界坐标系（需要第一帧的 lidar2global）
                                # 但这里我们没有第一帧的 lidar2global，所以暂时跳过合并
                                print(f"[Warning] Static map semantics shape {static_sem.shape} != current frame shape {occ_semantics.shape}. Skipping merge.")
                                merged_semantics = occ_semantics
                            else:
                                merged_semantics = occ_semantics
                    else:
                        merged_semantics = occ_semantics
                except Exception as exc:
                    print(f"[Warning] Failed to merge static map: {exc}. Using current frame only.")
                    merged_semantics = occ_semantics
            else:
                merged_semantics = occ_semantics

            # 3. 为了 Open3D 可视化，仍然使用点云（从合并后的语义网格提取）
            dyn_pts_world, dyn_labels = dyn_cache.get(state.frame_idx)
            pts_world = static_pts_world
            labels_world = static_labels
            if dyn_pts_world.shape[0] > 0:
                pts_world = np.concatenate([static_pts_world, dyn_pts_world], axis=0)
                labels_world = np.concatenate([static_labels, dyn_labels], axis=0)

            pts_ego = _world_to_ego(pts_world, ego2global)
            pts_ego, labels_world = _filter_local(pts_ego, labels_world)

            if args.downsample > 1 and pts_ego.shape[0] > 0:
                pts_ego = pts_ego[:: args.downsample]
                labels_world = labels_world[:: args.downsample]

            # 确保 pts_ego 和 labels_world 长度一致
            if pts_ego.shape[0] != labels_world.shape[0]:
                min_len = min(pts_ego.shape[0], labels_world.shape[0])
                pts_ego = pts_ego[:min_len]
                labels_world = labels_world[:min_len]
                print(
                    f"[Warning] Frame {state.frame_idx}: pts_ego ({pts_ego.shape[0]}) and "
                    f"labels_world ({labels_world.shape[0]}) length mismatch, truncated to {min_len}"
                )

            if vis is not None and pcd is not None:
                _update_pointcloud(pcd, pts_ego, labels_world)
                vis.update_geometry(pcd)

            # 4. 使用合并后的语义网格进行渲染（优先使用语义网格）
            # 注意：BEV 增强已经在步骤 1.5 中应用到 occ_semantics，所以这里不需要再传递 bev_layout
            if render_backend == "gsplat":
                sem_grid, dep_grid = _render_cams_gsplat(
                    info["cams"], 
                    tuple(args.image_size), 
                    semantics=merged_semantics,
                    voxel_origin=VOXEL_ORIGIN,
                    voxel_size=VOXEL_SIZE,
                    grid_size=GRID_SIZE,
                    empty_label_id=EMPTY_LABEL_ID,
                    bev_layout=None,  # BEV 增强已在步骤 1.5 中应用
                    use_gsplat_colormap=args.use_gsplat_colormap,
                )
            elif render_backend == "proj":
                # proj 后端仍然使用点云
                sem_grid, dep_grid = _render_cams_proj(info["cams"], tuple(args.image_size), pts_ego, labels_world)
            else:
                try:
                    sem_grid, dep_grid = _render_cams_gsplat(
                        info["cams"], 
                        tuple(args.image_size), 
                        semantics=merged_semantics,
                        voxel_origin=VOXEL_ORIGIN,
                        voxel_size=VOXEL_SIZE,
                        grid_size=GRID_SIZE,
                        empty_label_id=EMPTY_LABEL_ID,
                        bev_layout=None,  # BEV 增强已在步骤 1.5 中应用
                        use_gsplat_colormap=args.use_gsplat_colormap,
                    )
                    render_backend = "gsplat"
                except Exception as exc:
                    print(f"[Render] gsplat failed: {exc}. Falling back to projection renderer.")
                    render_backend = "proj"
                    sem_grid, dep_grid = _render_cams_proj(
                        info["cams"], tuple(args.image_size), pts_ego, labels_world
                    )

            if occ_renderer is not None:
                # 优先使用语义网格更新（参考 visualize_occ_dict）
                # 注意：merged_semantics 已经包含了 BEV 增强（在步骤 1.5 中应用）
                if merged_semantics is not None:
                    occ_renderer.update_from_semantics(merged_semantics)
                else:
                    # 回退到点云更新
                    occ_renderer.update_points(pts_ego, labels_world)
                occ_grid = occ_renderer.render_views(info["cams"])
                if occ_grid.shape[1] != sem_grid.shape[1]:
                    occ_grid = np.array(
                        Image.fromarray(occ_grid).resize(
                            (sem_grid.shape[1], occ_grid.shape[0]), resample=Image.NEAREST
                        )
                    )
                img = np.concatenate([sem_grid, dep_grid, occ_grid], axis=0)
            else:
                img = np.concatenate([sem_grid, dep_grid], axis=0)
            state.needs_update = False
            if save_dir is not None:
                if (save_counter % save_every) == 0:
                    out_path = os.path.join(save_dir, f"frame_{save_counter:06d}.jpg")
                    Image.fromarray(img).save(out_path)
                save_counter += 1

        if use_cv_window and img is not None and cv2_mod is not None:
            cv2_mod.imshow("Cameras (Semantic + Depth)", img)
        key = cv2_mod.waitKey(1) & 0xFF if use_cv_window and cv2_mod is not None else 255
        if vis is None and key != 255:
            if key in (ord("w"), ord("W")):
                _cb_forward(None)
            elif key in (ord("s"), ord("S")):
                _cb_backward(None)
            elif key in (ord("a"), ord("A")):
                _cb_left(None)
            elif key in (ord("d"), ord("D")):
                _cb_right(None)
            elif key == ord(" "):
                _cb_toggle_play(None)
            elif key in (ord("r"), ord("R")):
                _cb_reset(None)
            elif key in (ord("n"), ord("N")):
                _cb_next(None)
            elif key in (ord("p"), ord("P")):
                _cb_prev(None)
            elif key in (ord("q"), ord("Q")):
                _cb_quit(None)

        if vis is not None:
            vis.poll_events()
            vis.update_renderer()

    if vis is not None:
        vis.destroy_window()
    if use_cv_window and cv2_mod is not None:
        cv2_mod.destroyAllWindows()
    if display is not None:
        display.stop()


if __name__ == "__main__":
    main()

"""
python -m occ_tools.occ_sim_viewer \
  --imageset data/nuscenes_mini_infos_temporal_train_scene_v2.pkl \
  --gts-path data/gts \
  --scene-name 0796 \
  --fps 8 \
  --no-o3d \
  --save-dir ./out/frames \
  --control-file /tmp/occ_cmd.txt \
  --render-backend gsplat


""" 
