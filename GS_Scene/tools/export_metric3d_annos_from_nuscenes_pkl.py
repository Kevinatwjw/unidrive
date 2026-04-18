"""Export Metric3D-style annotation JSON from a nuScenes info PKL.

This repo already uses nuScenes temporal info PKLs (scene -> frames list).
Metric3D's `mono/tools/test_scale_cano.py` can consume a JSON file with:

    {"files": [{"rgb": "...", "cam_in": [fx, fy, cx, cy]}, ...]}

For pseudo-depth inference (no GT), only `rgb` and `cam_in` are required.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import pickle
from pathlib import Path
from typing import Any, Iterable


LOGGER = logging.getLogger(__name__)


DEFAULT_CAMERAS: tuple[str, ...] = (
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_FRONT_LEFT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
)


def _setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export Metric3D annos.json from nuScenes info pkl."
    )
    parser.add_argument(
        "--info_pkl",
        type=Path,
        default=None,
        help=(
            "Path to nuscenes_infos_*_scene.pkl (dict with keys: metadata, infos). "
            "Deprecated: prefer --info_pkls."
        ),
    )
    parser.add_argument(
        "--info_pkls",
        type=Path,
        nargs="+",
        default=None,
        help=(
            "One or more nuscenes_infos_*_scene.pkl paths. "
            "If provided, all PKLs will be merged (scenes concatenated) before export."
        ),
    )
    parser.add_argument(
        "--out_json",
        type=Path,
        required=True,
        help="Output JSON path (Metric3D annotation format).",
    )
    parser.add_argument(
        "--cameras",
        type=str,
        nargs="+",
        default=list(DEFAULT_CAMERAS),
        help="Camera names to export. Default: all 6 nuScenes cameras.",
    )
    parser.add_argument(
        "--path_prefix",
        type=str,
        default="",
        help=(
            "Optional prefix to prepend to each rgb path. "
            "Useful if `data_path` in PKL is relative to a different root."
        ),
    )
    parser.add_argument(
        "--abs_paths",
        action="store_true",
        help="Write absolute rgb paths in JSON (resolved from repo root).",
    )
    parser.add_argument(
        "--deduplicate",
        action="store_true",
        help="Drop duplicate (rgb path) entries across scenes/frames.",
    )
    parser.add_argument(
        "--max_items",
        type=int,
        default=-1,
        help="If >0, stop after exporting this many items.",
    )
    return parser.parse_args()


def _load_pkl(path: Path) -> dict[str, Any]:
    with path.open("rb") as f:
        obj = pickle.load(f)
    if not isinstance(obj, dict):
        raise TypeError(f"Expected dict in pkl, got {type(obj)}")
    if "infos" not in obj:
        raise KeyError("pkl dict missing key 'infos'")
    if not isinstance(obj["infos"], dict):
        raise TypeError(f"Expected obj['infos'] to be dict, got {type(obj['infos'])}")
    return obj


def _k_to_cam_in(k_3x3: Any) -> list[float]:
    # Accept list-of-lists, numpy array, etc. Index by [row][col].
    fx = float(k_3x3[0][0])
    fy = float(k_3x3[1][1])
    cx = float(k_3x3[0][2])
    cy = float(k_3x3[1][2])
    return [fx, fy, cx, cy]


def _iter_frames(infos: dict[str, Any]) -> Iterable[dict[str, Any]]:
    # Stable ordering for reproducibility.
    for scene_name in sorted(infos.keys()):
        frames = infos[scene_name]
        if not isinstance(frames, list):
            raise TypeError(f"Scene {scene_name} expected list, got {type(frames)}")
        for frame in frames:
            if not isinstance(frame, dict):
                raise TypeError(f"Frame expected dict, got {type(frame)}")
            yield frame


def _resolve_rgb_path(
    rgb_path: str,
    *,
    repo_root: Path,
    path_prefix: str,
    abs_paths: bool,
) -> str:
    if path_prefix:
        rgb_path = os.path.join(path_prefix, rgb_path)

    p = Path(rgb_path)
    if abs_paths:
        if not p.is_absolute():
            p = (repo_root / p).resolve()
        return str(p)
    return str(p.as_posix())


def main() -> None:
    _setup_logging()
    args = _parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    if args.info_pkls is not None and len(args.info_pkls) > 0:
        raw_paths = list(args.info_pkls)
    elif args.info_pkl is not None:
        raw_paths = [args.info_pkl]
    else:
        raise ValueError("Please provide --info_pkls (recommended) or --info_pkl.")

    info_pkls: list[Path] = []
    for p in raw_paths:
        pp = p if p.is_absolute() else (repo_root / p).resolve()
        info_pkls.append(pp)

    merged_infos: dict[str, Any] = {}
    for pkl_path in info_pkls:
        LOGGER.info("Loading pkl: %s", pkl_path)
        obj = _load_pkl(pkl_path)
        infos_i: dict[str, Any] = obj["infos"]
        for scene_name, frames in infos_i.items():
            if scene_name not in merged_infos:
                merged_infos[scene_name] = frames
            else:
                # If the same scene appears in multiple pkls, concatenate frames.
                # (Deduplication is handled later by rgb path if enabled.)
                if not isinstance(merged_infos[scene_name], list) or not isinstance(
                    frames, list
                ):
                    raise TypeError(
                        f"Scene {scene_name} expected lists for merging, got "
                        f"{type(merged_infos[scene_name])} and {type(frames)}"
                    )
                merged_infos[scene_name] = merged_infos[scene_name] + frames

    cameras = list(args.cameras)
    LOGGER.info("Cameras: %s", cameras)

    files: list[dict[str, Any]] = []
    seen_rgb: set[str] = set()

    exported = 0
    for frame in _iter_frames(merged_infos):
        cams = frame.get("cams", None)
        if not isinstance(cams, dict):
            continue

        for cam in cameras:
            cam_info = cams.get(cam, None)
            if not isinstance(cam_info, dict):
                continue

            data_path = cam_info.get("data_path", None)
            k_3x3 = cam_info.get("cam_intrinsic", None)
            if not isinstance(data_path, str) or not data_path:
                continue
            if k_3x3 is None:
                continue

            rgb = _resolve_rgb_path(
                data_path,
                repo_root=repo_root,
                path_prefix=args.path_prefix,
                abs_paths=args.abs_paths,
            )
            if args.deduplicate and rgb in seen_rgb:
                continue

            # `camera` is not required by Metric3D, but is convenient for
            # downstream filtering and per-view export. `folder` is consumed by
            # Metric3D's custom data loader for output directory naming.
            item = {
                "rgb": rgb,
                "cam_in": _k_to_cam_in(k_3x3),
                "camera": cam,
                "folder": cam,
            }
            files.append(item)
            seen_rgb.add(rgb)
            exported += 1

            if args.max_items > 0 and exported >= args.max_items:
                break
        if args.max_items > 0 and exported >= args.max_items:
            break

    out_json = args.out_json
    if not out_json.is_absolute():
        out_json = (repo_root / out_json).resolve()
    out_json.parent.mkdir(parents=True, exist_ok=True)

    payload = {"files": files}
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    LOGGER.info("Wrote %d items to %s", len(files), out_json)


if __name__ == "__main__":
    main()

