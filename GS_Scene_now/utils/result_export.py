"""Compact validation visualization export utilities."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import imageio
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch import Tensor

from .metrics import NUSCENES_OCC3D_CLASS_NAMES, NUSCENES_OCC3D_PALETTE


def _to_hwc_u8_rgb(img_chw: Tensor) -> np.ndarray:
    img = img_chw.detach().cpu().float().clamp(0.0, 1.0)
    return (img.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)


def _semantic_to_color(label_hw: Tensor, palette: np.ndarray) -> np.ndarray:
    label = label_hw.detach().cpu().long().numpy()
    label = np.clip(label, 0, palette.shape[0] - 1)
    return palette[label]


def _normal_to_color(normal_chw: Tensor) -> np.ndarray:
    normal = normal_chw.detach().cpu().float().clamp(-1.0, 1.0)
    return (((normal.permute(1, 2, 0).numpy() + 1.0) * 0.5) * 255.0).round().astype(np.uint8)


def _mask_to_color(mask_hw: Tensor) -> np.ndarray:
    mask = mask_hw.detach().cpu().float()
    while mask.dim() > 2:
        mask = mask.squeeze(0)
    mask = mask.clamp(0.0, 1.0).numpy()
    mask_u8 = (mask * 255.0).round().astype(np.uint8)
    return np.stack([mask_u8] * 3, axis=-1)


def _binary_mask_to_color(
    mask_hw: Tensor,
    *,
    fg: tuple[int, int, int],
    bg: tuple[int, int, int] = (24, 24, 24),
) -> np.ndarray:
    mask = mask_hw.detach().cpu().float()
    while mask.dim() > 2:
        mask = mask.squeeze(0)
    mask = mask > 0.5
    canvas = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
    canvas[...] = np.array(bg, dtype=np.uint8)
    canvas[mask.numpy()] = np.array(fg, dtype=np.uint8)
    return canvas


def _rgb_error_to_color(gt_rgb_chw: Tensor, pred_rgb_chw: Tensor) -> np.ndarray:
    gt = gt_rgb_chw.detach().cpu().float().clamp(0.0, 1.0)
    pred = pred_rgb_chw.detach().cpu().float().clamp(0.0, 1.0)
    err = (pred - gt).abs().mean(dim=0).clamp(0.0, 1.0)
    err_u8 = (err.numpy() * 255.0).round().astype(np.uint8)
    heat = np.zeros((err_u8.shape[0], err_u8.shape[1], 3), dtype=np.uint8)
    heat[..., 0] = err_u8
    heat[..., 1] = (err_u8.astype(np.float32) * 0.45).round().astype(np.uint8)
    return heat


def _depth_to_color(depth_hw: Tensor) -> np.ndarray:
    depth = depth_hw.detach().cpu().float()
    while depth.dim() > 2:
        depth = depth.squeeze(0)
    valid = depth > 0
    if valid.any():
        valid_depth = depth[valid]
        near = torch.quantile(valid_depth, 0.02)
        far = torch.quantile(valid_depth, 0.98)
        far = torch.maximum(far, near + 1e-3)
        inv = (1.0 / depth.clamp(min=1e-3) - 1.0 / far) / (1.0 / near - 1.0 / far + 1e-6)
        inv = inv.clamp(0.0, 1.0)
        inv = torch.where(valid, inv, torch.zeros_like(inv))
    else:
        inv = torch.zeros_like(depth)
    depth_u8 = (inv.numpy() * 255.0).round().astype(np.uint8)
    return np.stack([depth_u8] * 3, axis=-1)


def _blank_panel(height: int, width: int, value: int = 24) -> np.ndarray:
    return np.full((height, width, 3), value, dtype=np.uint8)


def _save_png(arr_hwc_u8: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr_hwc_u8).save(path)


def _annotate_panel(arr_hwc_u8: np.ndarray, title: str) -> np.ndarray:
    img = Image.fromarray(arr_hwc_u8)
    w, h = img.size
    bar_h = max(28, h // 16)
    canvas = Image.new("RGB", (w, h + bar_h), color=(20, 20, 20))
    canvas.paste(img, (0, bar_h))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
    except (IOError, OSError):
        font = ImageFont.load_default()
    draw.text((8, 5), title, fill=(235, 235, 235), font=font)
    return np.asarray(canvas)


def _make_grid(panels: List[np.ndarray], cols: int = 3, pad: int = 6) -> np.ndarray:
    if not panels:
        raise ValueError("No panels to compose.")
    h = max(panel.shape[0] for panel in panels)
    w = max(panel.shape[1] for panel in panels)
    rows = (len(panels) + cols - 1) // cols
    out = np.zeros((rows * h + (rows + 1) * pad, cols * w + (cols + 1) * pad, 3), dtype=np.uint8)
    out[:] = np.array((30, 30, 30), dtype=np.uint8)
    for idx, panel in enumerate(panels):
        row = idx // cols
        col = idx % cols
        y0 = pad + row * (h + pad)
        x0 = pad + col * (w + pad)
        ph, pw = panel.shape[:2]
        out[y0:y0 + ph, x0:x0 + pw] = panel
    return out


def _append_export_index(vis_root: Path, record: dict) -> None:
    index_path = vis_root / "index.jsonl"
    with index_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


@dataclass
class ValidationResultExporter:
    result_dir: Path
    num_classes: int
    anchor_batch: int = 0
    anchor_b: int = 0
    anchor_t: int = 0
    anchor_view: int = 0
    sequence_fps: int = 6
    export_gif: bool = True
    export_mp4: bool = False
    export_compact_vis: bool = True

    def __post_init__(self) -> None:
        self.vis_root = self.result_dir / "vis"
        self.vis_root.mkdir(parents=True, exist_ok=True)
        self.palette = NUSCENES_OCC3D_PALETTE
        self.class_names = NUSCENES_OCC3D_CLASS_NAMES
        self._seq_frames: List[tuple[int, np.ndarray]] = []
        self._seq_scene: str = ""

    def should_export(self, batch_idx: int, b_idx: int, t_idx: int, v_idx: int) -> bool:
        return (
            batch_idx == self.anchor_batch
            and b_idx == self.anchor_b
            and t_idx == self.anchor_t
            and v_idx == self.anchor_view
        )

    def should_collect_sequence(self, batch_idx: int, b_idx: int, v_idx: int) -> bool:
        return (
            batch_idx == self.anchor_batch
            and b_idx == self.anchor_b
            and v_idx == self.anchor_view
        )

    def _build_panel_bank(
        self,
        *,
        gt_rgb_chw: Tensor,
        pred_rgb_chw: Optional[Tensor],
        gt_depth_hw: Optional[Tensor],
        pred_depth_chw: Tensor,
        gt_sem_hw: Optional[Tensor],
        pred_sem_logits_chw: Tensor,
        gt_normal_chw: Optional[Tensor],
        pred_normal_chw: Tensor,
        alpha_shared_chw: Optional[Tensor] = None,
        scene_rgb_chw: Optional[Tensor] = None,
        sky_rgb_chw: Optional[Tensor] = None,
        sky_alpha_chw: Optional[Tensor] = None,
        gt_dynamic_mask_hw: Optional[Tensor] = None,
        gt_sky_mask_hw: Optional[Tensor] = None,
    ) -> Dict[str, np.ndarray]:
        pred_sem_hw = pred_sem_logits_chw.argmax(dim=0)
        if gt_sem_hw is None:
            gt_sem_hw = pred_sem_hw.new_zeros(pred_sem_hw.shape)
        if gt_normal_chw is None:
            gt_normal_chw = pred_normal_chw.new_zeros(pred_normal_chw.shape)
        rgb_h = int(gt_rgb_chw.shape[-2])
        rgb_w = int(gt_rgb_chw.shape[-1])
        depth_h = int(pred_depth_chw.shape[-2])
        depth_w = int(pred_depth_chw.shape[-1])
        gt_rgb_panel = _annotate_panel(_to_hwc_u8_rgb(gt_rgb_chw), "GT RGB")
        if pred_rgb_chw is not None and pred_rgb_chw.shape[0] == 3:
            pred_rgb_panel = _annotate_panel(_to_hwc_u8_rgb(pred_rgb_chw), "Pred Final RGB")
            error_panel = _annotate_panel(_rgb_error_to_color(gt_rgb_chw, pred_rgb_chw), "RGB Error")
        else:
            pred_rgb_panel = _annotate_panel(
                _blank_panel(rgb_h, rgb_w),
                "Pred Final RGB",
            )
            error_panel = _annotate_panel(_blank_panel(rgb_h, rgb_w), "RGB Error")
        if gt_depth_hw is not None:
            gt_depth_panel = _annotate_panel(_depth_to_color(gt_depth_hw), "GT Depth")
        else:
            gt_depth_panel = _annotate_panel(
                _blank_panel(depth_h, depth_w),
                "GT Depth",
            )
        alpha_shared_panel = _annotate_panel(
            _mask_to_color(alpha_shared_chw) if alpha_shared_chw is not None else _blank_panel(depth_h, depth_w),
            "Scene Alpha",
        )
        scene_rgb_panel = _annotate_panel(
            _to_hwc_u8_rgb(scene_rgb_chw) if scene_rgb_chw is not None else _blank_panel(rgb_h, rgb_w),
            "Scene RGB Contrib",
        )
        sky_rgb_panel = _annotate_panel(
            _to_hwc_u8_rgb(sky_rgb_chw) if sky_rgb_chw is not None else _blank_panel(rgb_h, rgb_w),
            "Sky RGB Contrib",
        )
        sky_alpha_panel = _annotate_panel(
            _mask_to_color(sky_alpha_chw) if sky_alpha_chw is not None else _blank_panel(depth_h, depth_w),
            "Sky Alpha",
        )
        gt_sky_mask_panel = _annotate_panel(
            _binary_mask_to_color(gt_sky_mask_hw, fg=(70, 140, 255))
            if gt_sky_mask_hw is not None
            else _blank_panel(depth_h, depth_w),
            "Sky Mask",
        )
        dyn_mask_panel = _annotate_panel(
            _binary_mask_to_color(gt_dynamic_mask_hw, fg=(255, 120, 80))
            if gt_dynamic_mask_hw is not None
            else _blank_panel(depth_h, depth_w),
            "Dynamic Mask",
        )
        return {
            "gt_rgb": gt_rgb_panel,
            "pred_rgb": pred_rgb_panel,
            "rgb_error": error_panel,
            "scene_rgb": scene_rgb_panel,
            "sky_rgb": sky_rgb_panel,
            "gt_depth": gt_depth_panel,
            "pred_depth": _annotate_panel(_depth_to_color(pred_depth_chw), "Pred Depth"),
            "gt_sem": _annotate_panel(_semantic_to_color(gt_sem_hw, self.palette), "GT Semantic"),
            "pred_sem": _annotate_panel(_semantic_to_color(pred_sem_hw, self.palette), "Pred Semantic"),
            "gt_normal": _annotate_panel(_normal_to_color(gt_normal_chw), "GT Normal"),
            "pred_normal": _annotate_panel(_normal_to_color(pred_normal_chw), "Pred Normal"),
            "scene_alpha": alpha_shared_panel,
            "sky_alpha": sky_alpha_panel,
            "sky_mask": gt_sky_mask_panel,
            "dynamic_mask": dyn_mask_panel,
        }

    @staticmethod
    def _build_overview_grid(panels: Dict[str, np.ndarray]) -> np.ndarray:
        ordered = [
            panels["gt_rgb"],
            panels["pred_rgb"],
            panels["rgb_error"],
            panels["scene_rgb"],
            panels["sky_rgb"],
            panels["scene_alpha"],
            panels["sky_alpha"],
            panels["sky_mask"],
        ]
        return _make_grid(ordered, cols=4)

    @staticmethod
    def _build_geometry_grid(panels: Dict[str, np.ndarray]) -> np.ndarray:
        ordered = [
            panels["gt_depth"],
            panels["pred_depth"],
            panels["gt_sem"],
            panels["pred_sem"],
            panels["gt_normal"],
            panels["pred_normal"],
            panels["dynamic_mask"],
        ]
        return _make_grid(ordered, cols=4)

    def collect_sequence_frame(
        self,
        *,
        scene_name: str,
        t_idx: int,
        gt_rgb_chw: Tensor,
        pred_depth_chw: Tensor,
        pred_sem_logits_chw: Tensor,
        pred_normal_chw: Tensor,
        pred_rgb_chw: Optional[Tensor] = None,
        gt_depth_hw: Optional[Tensor] = None,
        gt_sem_hw: Optional[Tensor] = None,
        gt_normal_chw: Optional[Tensor] = None,
        alpha_shared_chw: Optional[Tensor] = None,
        scene_rgb_chw: Optional[Tensor] = None,
        sky_rgb_chw: Optional[Tensor] = None,
        sky_alpha_chw: Optional[Tensor] = None,
        gt_dynamic_mask_hw: Optional[Tensor] = None,
        gt_sky_mask_hw: Optional[Tensor] = None,
    ) -> None:
        panels = self._build_panel_bank(
            gt_rgb_chw=gt_rgb_chw,
            pred_rgb_chw=pred_rgb_chw,
            gt_depth_hw=gt_depth_hw,
            pred_depth_chw=pred_depth_chw,
            gt_sem_hw=gt_sem_hw,
            pred_sem_logits_chw=pred_sem_logits_chw,
            gt_normal_chw=gt_normal_chw,
            pred_normal_chw=pred_normal_chw,
            alpha_shared_chw=alpha_shared_chw,
            scene_rgb_chw=scene_rgb_chw,
            sky_rgb_chw=sky_rgb_chw,
            sky_alpha_chw=sky_alpha_chw,
            gt_dynamic_mask_hw=gt_dynamic_mask_hw,
            gt_sky_mask_hw=gt_sky_mask_hw,
        )
        overview = self._build_overview_grid(panels)
        self._seq_frames.append((int(t_idx), overview))
        self._seq_scene = scene_name

    def flush_sequence(self, epoch: int) -> Optional[Path]:
        if not self._seq_frames:
            return None
        out_dir = self.vis_root / f"epoch_{epoch:04d}"
        out_dir.mkdir(parents=True, exist_ok=True)
        frames = [frame for _, frame in sorted(self._seq_frames, key=lambda item: item[0])]
        gif_path = out_dir / "temporal_overview.gif"
        if self.export_gif:
            imageio.mimsave(gif_path, frames, duration=max(0.05, 1.0 / float(self.sequence_fps)))
        if self.export_mp4:
            mp4_path = out_dir / "temporal_overview.mp4"
            imageio.mimsave(mp4_path, frames, fps=self.sequence_fps)
        self._seq_frames.clear()
        return gif_path if self.export_gif else out_dir

    def export(
        self,
        *,
        epoch: int,
        scene_name: str,
        token: str,
        gt_rgb_chw: Tensor,
        pred_depth_chw: Tensor,
        pred_sem_logits_chw: Tensor,
        pred_normal_chw: Tensor,
        gt_depth_hw: Optional[Tensor] = None,
        gt_sem_hw: Optional[Tensor] = None,
        gt_normal_chw: Optional[Tensor] = None,
        extra_metrics: Optional[Dict[str, float]] = None,
        pred_rgb_chw: Optional[Tensor] = None,
        alpha_shared_chw: Optional[Tensor] = None,
        scene_rgb_chw: Optional[Tensor] = None,
        sky_rgb_chw: Optional[Tensor] = None,
        sky_alpha_chw: Optional[Tensor] = None,
        gt_dynamic_mask_hw: Optional[Tensor] = None,
        gt_sky_mask_hw: Optional[Tensor] = None,
    ) -> Path:
        # 将可视化输出简化为「按 epoch 分文件夹」，避免为每个样本再建一层目录。
        # 高斯点云（PLY）仍由上游逻辑控制保存路径，这里只影响图片等可视化结果。
        out_dir = self.vis_root / f"epoch_{epoch:04d}"
        out_dir.mkdir(parents=True, exist_ok=True)
        base_name = f"{scene_name}_{token}"

        panels = self._build_panel_bank(
            gt_rgb_chw=gt_rgb_chw,
            pred_rgb_chw=pred_rgb_chw,
            gt_depth_hw=gt_depth_hw,
            pred_depth_chw=pred_depth_chw,
            gt_sem_hw=gt_sem_hw,
            pred_sem_logits_chw=pred_sem_logits_chw,
            gt_normal_chw=gt_normal_chw,
            pred_normal_chw=pred_normal_chw,
            alpha_shared_chw=alpha_shared_chw,
            scene_rgb_chw=scene_rgb_chw,
            sky_rgb_chw=sky_rgb_chw,
            sky_alpha_chw=sky_alpha_chw,
            gt_dynamic_mask_hw=gt_dynamic_mask_hw,
            gt_sky_mask_hw=gt_sky_mask_hw,
        )
        overview = self._build_overview_grid(panels)
        geometry = self._build_geometry_grid(panels)
        _save_png(overview, out_dir / f"{base_name}_overview_grid.png")
        _save_png(geometry, out_dir / f"{base_name}_geometry_grid.png")

        record = {
            "epoch": epoch,
            "scene_name": scene_name,
            "token": token,
            "path": str(out_dir / f"{base_name}_overview_grid.png"),
            "geometry_path": str(out_dir / f"{base_name}_geometry_grid.png"),
            "export_compact_vis": self.export_compact_vis,
        }
        if extra_metrics:
            record["metrics"] = extra_metrics
        _append_export_index(self.vis_root, record)
        return out_dir
