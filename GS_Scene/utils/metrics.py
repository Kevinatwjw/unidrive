"""统一验证指标模块 (Paper-Grade)。

指标覆盖 (对标 CVPR 2024-2025 Driving 3DGS 论文标准):
  ── NVS 渲染质量: PSNR, SSIM, LPIPS (VGG backbone)
  ── 2D 语义: mIoU (confusion matrix)
  ── 3D OCC 语义: mIoU, per-class IoU, Scene Completion IoU, Precision, Recall
  ── 深度: AbsRel, SqRel, RMSE, RMSElog, δ<1.25, δ<1.25², δ<1.25³
  ── 法向: Mean Angular Error, % within 11.25°, 22.5°, 30°

参考实现来源:
  - GaussianOcc/utils/loss_metric.py: compute_errors (Monodepth2 标准深度 7 指标)
  - VolSplat/src/evaluation/metrics.py: PSNR/SSIM/LPIPS (VGG, skimage SSIM)
  - SUGOcc/evaluation/occ_metric_nus.py: Occ3D Metric_mIoU / Metric_FScore
  - COTR/mmdet3d/datasets/occ_metrics.py: NuScenes 18-class mIoU
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from losses.functional import masked_ssim

# NuScenes Occ3D 标准 18 类 + BEV 扩展 2 类 = 20 类
# 0-16: NuScenes Occ3D 原始语义
# 17: free (Occ3D 标准)
# 18-19: BEV layout 细分的 driveable_surface 子类
#        (crosswalk=17, road_divider=18, lane_divider=19)
#        注：voxel_dataset.py replace_occ_grid_with_bev 将 driveable_surface(11)
#        按 BEV layout 拆分为 17/18/19。但 free 在数据加载时已被映射为 0。
#        因此 3D 标签空间为 {0, 1-16, 17, 18, 19}，共 20 个有效类别。
NUSCENES_OCC3D_CLASS_NAMES: List[str] = [
    "others",              # 0  (ignore / empty)
    "barrier",             # 1
    "bicycle",             # 2
    "bus",                 # 3
    "car",                 # 4
    "construction_vehicle",# 5
    "motorcycle",          # 6
    "pedestrian",          # 7
    "traffic_cone",        # 8
    "trailer",             # 9
    "truck",               # 10
    "driveable_surface",   # 11
    "other_flat",          # 12
    "sidewalk",            # 13
    "terrain",             # 14
    "manmade",             # 15
    "vegetation",          # 16
    "crosswalk",           # 17  (BEV 扩展: 人行横道)
    "road_divider",        # 18  (BEV 扩展: 道路分隔线)
    "lane_divider",        # 19  (BEV 扩展: 车道线)
]

# 对应 20 类调色板 (RGB, uint8)
NUSCENES_OCC3D_PALETTE: np.ndarray = np.array([
    [  0,   0,   0],  #  0: others / ignore → black
    [255, 120,  50],  #  1: barrier
    [255, 192, 203],  #  2: bicycle
    [255, 255,   0],  #  3: bus
    [  0, 150, 245],  #  4: car
    [  0, 255, 255],  #  5: construction_vehicle
    [200, 180,   0],  #  6: motorcycle
    [255,   0,   0],  #  7: pedestrian
    [255, 240, 150],  #  8: traffic_cone
    [135,  60,   0],  #  9: trailer
    [160,  32, 240],  # 10: truck
    [255, 228, 196],  # 11: driveable_surface
    [128,  64, 128],  # 12: other_flat
    [244,  35, 232],  # 13: sidewalk
    [107, 142,  35],  # 14: terrain
    [ 70,  70,  70],  # 15: manmade
    [ 40, 150,  60],  # 16: vegetation
    [255, 165,   0],  # 17: crosswalk (橙色)
    [220, 220,   0],  # 18: road_divider (黄色)
    [  0, 255, 128],  # 19: lane_divider (青绿色)
], dtype=np.uint8)


# =====================================================================
# Image-Quality Metrics: PSNR / SSIM / LPIPS
# 参考: VolSplat/src/evaluation/metrics.py
# =====================================================================

@torch.no_grad()
def compute_psnr(
    gt: Tensor,
    pred: Tensor,
    valid_mask: Optional[Tensor] = None,
) -> float:
    """PSNR between [0,1] images. Shape: [C,H,W] or [B,C,H,W]."""
    gt = gt.float().clamp(0.0, 1.0)
    pred = pred.float().clamp(0.0, 1.0)
    diff = (gt - pred) ** 2
    if valid_mask is not None:
        if valid_mask.dim() == gt.dim() - 1:
            valid_mask = valid_mask.unsqueeze(0)
        if valid_mask.dim() == gt.dim() - 2:
            valid_mask = valid_mask.unsqueeze(1)
        mask = valid_mask.to(dtype=gt.dtype).expand_as(gt)
        denom = mask.sum().clamp(min=1.0)
        mse = (diff * mask).sum() / denom
    else:
        mse = diff.mean()
    if mse == 0:
        return 100.0
    return float((-10.0 * mse.log10()).item())


@torch.no_grad()
def compute_ssim(
    gt: Tensor,
    pred: Tensor,
    valid_mask: Optional[Tensor] = None,
) -> float:
    """Masked SSIM on [C,H,W] images."""
    gt_4d = gt.unsqueeze(0).detach().float().clamp(0.0, 1.0)
    pred_4d = pred.unsqueeze(0).detach().float().clamp(0.0, 1.0)
    mask_4d = None
    if valid_mask is not None:
        mask_4d = valid_mask.detach().float()
        if mask_4d.dim() == 2:
            mask_4d = mask_4d.unsqueeze(0).unsqueeze(0)
        elif mask_4d.dim() == 3:
            mask_4d = mask_4d.unsqueeze(0)
    val = masked_ssim(
        pred_4d,
        gt_4d,
        mask=mask_4d,
        window_size=11,
    )
    return float(val)


@lru_cache(maxsize=1)
def _get_lpips_model(device_str: str):
    """Lazy-load LPIPS VGG model (standard backbone for papers)."""
    # lpips 内部使用已弃用的 torchvision pretrained 参数和 torch.load(weights_only=False)，
    # 这些是已知的第三方库行为，屏蔽以保持训练日志整洁。
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning, module="torchvision")
        warnings.filterwarnings("ignore", category=FutureWarning, module="torch")
        from lpips import LPIPS
        model = LPIPS(net="vgg")
    model.eval()
    model = model.to(torch.device(device_str))
    for p in model.parameters():
        p.requires_grad_(False)
    return model


@torch.no_grad()
def compute_lpips(
    gt: Tensor,
    pred: Tensor,
    valid_mask: Optional[Tensor] = None,
) -> float:
    """LPIPS (VGG). Input shape: [C,H,W], values in [0,1]."""
    dev = str(gt.device)
    lpips_model = _get_lpips_model(dev)
    gt_4d = gt.unsqueeze(0).float().clamp(0.0, 1.0)
    pred_4d = pred.unsqueeze(0).float().clamp(0.0, 1.0)
    if valid_mask is not None:
        mask = valid_mask.float()
        if mask.dim() == 2:
            mask = mask.unsqueeze(0).unsqueeze(0)
        elif mask.dim() == 3:
            mask = mask.unsqueeze(0)
        gt_4d = gt_4d * mask
        pred_4d = pred_4d * mask
    val = lpips_model(gt_4d, pred_4d, normalize=True)
    return float(val.item())


# =====================================================================
# Depth Metrics: AbsRel / SqRel / RMSE / RMSElog / δ1 / δ2 / δ3
# 参考: GaussianOcc/utils/loss_metric.py  compute_errors (Monodepth2)
# =====================================================================

@torch.no_grad()
def compute_depth_metrics(
    gt: Tensor,
    pred: Tensor,
    valid_mask: Optional[Tensor] = None,
    min_depth: float = 1e-3,
    max_depth: float = 80.0,
) -> Dict[str, float]:
    """计算标准 Monodepth2 7-指标深度评估。

    Args:
        gt:   [H,W] or [1,H,W] ground-truth depth.
        pred: [H,W] or [1,H,W] predicted depth.
        valid_mask: boolean mask for valid pixels.
        min_depth / max_depth: clamp range.

    Returns:
        dict with keys: abs_rel, sq_rel, rmse, rmse_log, delta_1, delta_2, delta_3.
    """
    gt_f = gt.detach().cpu().float().reshape(-1)
    pred_f = pred.detach().cpu().float().reshape(-1)

    if valid_mask is not None:
        mask = valid_mask.detach().cpu().bool().reshape(-1)
    else:
        mask = gt_f > 0

    mask = mask & (gt_f >= min_depth) & (gt_f <= max_depth) & (pred_f > 0)

    if mask.sum() < 10:
        return {
            "abs_rel": float("nan"),
            "sq_rel": float("nan"),
            "rmse": float("nan"),
            "rmse_log": float("nan"),
            "delta_1": float("nan"),
            "delta_2": float("nan"),
            "delta_3": float("nan"),
        }

    g = gt_f[mask].numpy()
    p = pred_f[mask].numpy()
    p = np.clip(p, min_depth, max_depth)

    thresh = np.maximum(g / p, p / g)
    delta_1 = float((thresh < 1.25).mean())
    delta_2 = float((thresh < 1.25**2).mean())
    delta_3 = float((thresh < 1.25**3).mean())

    rmse = float(np.sqrt(((g - p) ** 2).mean()))
    rmse_log = float(np.sqrt(((np.log(g) - np.log(p)) ** 2).mean()))
    abs_rel = float(np.mean(np.abs(g - p) / g))
    sq_rel = float(np.mean(((g - p) ** 2) / g))

    return {
        "abs_rel": abs_rel,
        "sq_rel": sq_rel,
        "rmse": rmse,
        "rmse_log": rmse_log,
        "delta_1": delta_1,
        "delta_2": delta_2,
        "delta_3": delta_3,
    }


# =====================================================================
# Normal Metrics: MAE / % within thresholds
# =====================================================================

@torch.no_grad()
def compute_normal_metrics(
    gt: Tensor,
    pred: Tensor,
    valid_mask: Optional[Tensor] = None,
) -> Dict[str, float]:
    """法向评估 (标准 5 指标).

    Args:
        gt:   [3,H,W] GT normal.
        pred: [3,H,W] predicted normal.
        valid_mask: [H,W] boolean.

    Returns:
        dict with keys: mean_ae, median_ae, pct_11_25, pct_22_5, pct_30.
    """
    pn = F.normalize(pred.detach().float(), p=2, dim=0)
    gn = F.normalize(gt.detach().float(), p=2, dim=0)
    dot = torch.clamp((pn * gn).sum(dim=0), -1.0, 1.0)
    ang_deg = torch.acos(dot) * (180.0 / math.pi)

    if valid_mask is not None:
        valid = valid_mask.detach().bool()
    else:
        valid = gt.norm(dim=0) > 0.1

    if valid.sum() < 10:
        return {
            "mean_ae": float("nan"),
            "median_ae": float("nan"),
            "pct_11_25": float("nan"),
            "pct_22_5": float("nan"),
            "pct_30": float("nan"),
        }

    angles = ang_deg[valid]
    return {
        "mean_ae": float(angles.mean().item()),
        "median_ae": float(angles.median().item()),
        "pct_11_25": float((angles < 11.25).float().mean().item()) * 100.0,
        "pct_22_5": float((angles < 22.5).float().mean().item()) * 100.0,
        "pct_30": float((angles < 30.0).float().mean().item()) * 100.0,
    }


# =====================================================================
# Confusion Matrix mIoU (2D / 3D)
# =====================================================================

def _update_confusion(
    conf: Tensor,
    pred: Tensor,
    target: Tensor,
    num_classes: int,
    ignore_index: int,
) -> None:
    valid = target != ignore_index
    if not valid.any():
        return
    p = pred[valid].to(torch.int64)
    t = target[valid].to(torch.int64)
    ids = t * num_classes + p
    bins = torch.bincount(ids, minlength=num_classes * num_classes)
    conf += bins.reshape(num_classes, num_classes)


def _iou_from_confusion(
    conf: Tensor,
    ignore_index: int,
) -> tuple[np.ndarray, float]:
    """Return per-class IoU array and mIoU (excluding ignore_index)."""
    tp = conf.diag().to(torch.float64)
    fp = conf.sum(dim=0).to(torch.float64) - tp
    fn = conf.sum(dim=1).to(torch.float64) - tp
    denom = tp + fp + fn

    iou = torch.zeros_like(tp)
    valid = denom > 0
    iou[valid] = tp[valid] / denom[valid]

    keep = torch.arange(conf.shape[0], device=conf.device) != ignore_index
    mean_valid = valid & keep
    if mean_valid.any():
        miou = float(iou[mean_valid].mean().item())
    else:
        miou = 0.0
    return iou.cpu().numpy(), miou


# =====================================================================
# 3D OCC Scene Completion (binary occupied/free)
# 参考: SUGOcc/evaluation/occ_metric_nus.py Metric_SSC
# =====================================================================

def _scene_completion_from_confusion(
    conf: Tensor,
    empty_index: int = 0,
) -> Dict[str, float]:
    """Scene completion IoU/Precision/Recall (binary: occupied vs empty).

    In our 20-class scheme: class 0 = empty, classes 1-19 = occupied.
    """
    n = conf.shape[0]
    conf_np = conf.cpu().to(torch.float64).numpy()
    occ_ids = [i for i in range(n) if i != empty_index]
    if len(occ_ids) == 0:
        return {"sc_iou": 0.0, "sc_precision": 0.0, "sc_recall": 0.0}
    tp = conf_np[np.ix_(occ_ids, occ_ids)].sum()
    fp = conf_np[empty_index, occ_ids].sum()
    fn = conf_np[np.ix_(occ_ids, [empty_index])].sum()
    denom = tp + fp + fn
    if denom == 0:
        return {"sc_iou": 0.0, "sc_precision": 0.0, "sc_recall": 0.0}
    return {
        "sc_iou": float(tp / denom),
        "sc_precision": float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0,
        "sc_recall": float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0,
    }


# =====================================================================
# Aggregated Validation Metrics
# =====================================================================

# BEV 扩展子类到 driveable_surface 的归并映射 (用于 2D mIoU 计算)
# 2D GT 标签空间只有 0-16，渲染 argmax 可能产生 17/18/19，需要归并
_SUBCLASS_COLLAPSE_MAP: Dict[int, int] = {17: 11, 18: 11, 19: 11}

@dataclass
class ValidationMetrics:
    """论文级验证指标聚合器。"""

    num_classes: int
    ignore_index: int = 0
    class_names: List[str] = field(default_factory=lambda: NUSCENES_OCC3D_CLASS_NAMES)

    def __post_init__(self) -> None:
        self.conf_2d = torch.zeros(self.num_classes, self.num_classes, dtype=torch.int64)
        self.conf_3d = torch.zeros(self.num_classes, self.num_classes, dtype=torch.int64)

        # Per-image NVS metrics accumulators
        self._psnr_sum = 0.0
        self._ssim_sum = 0.0
        self._lpips_sum = 0.0
        self._nvs_count = 0

        # Depth: online accumulation
        self._depth_metrics_accum: Dict[str, float] = {}
        self._depth_count = 0

        # Normal: online accumulation
        self._normal_metrics_accum: Dict[str, float] = {}
        self._normal_count = 0

    # --- 2D Semantic ---
    def update_2d_semantic(self, pred_logits: Tensor, gt_labels: Tensor) -> None:
        """2D mIoU 更新，自动将 BEV 子类 (17/18/19) 归并回 driveable_surface (11)。

        这是因为 2D GT (sem_mask_2d) 来自 _decode_semantic_mask，标签空间只有 0-16，
        不含 BEV 扩展类。渲染输出的 argmax 可能产生 17/18/19，必须归并否则 mIoU 被拉低。
        """
        pred = pred_logits.argmax(dim=1)
        for src, dst in _SUBCLASS_COLLAPSE_MAP.items():
            pred[pred == src] = dst
        _update_confusion(
            self.conf_2d, pred.cpu(), gt_labels.cpu(),
            self.num_classes, self.ignore_index,
        )

    # --- 3D Semantic ---
    def update_3d_semantic(self, voxel_logits: Tensor, voxel_labels: Tensor) -> None:
        if voxel_logits.dim() == 3:
            n, k, c = voxel_logits.shape
            if voxel_labels.shape[0] != n:
                raise ValueError(
                    f"3D mIoU shape mismatch: logits N={n}, labels N={voxel_labels.shape[0]}"
                )
            pred = voxel_logits.argmax(dim=-1).reshape(n * k)
            gt = voxel_labels.repeat_interleave(k)
        elif voxel_logits.dim() == 2:
            if voxel_logits.shape[0] != voxel_labels.shape[0]:
                raise ValueError("3D mIoU shape mismatch for [N,C] logits and labels")
            pred = voxel_logits.argmax(dim=-1)
            gt = voxel_labels
        else:
            raise ValueError(f"Unsupported voxel_logits shape: {tuple(voxel_logits.shape)}")
        _update_confusion(
            self.conf_3d, pred.cpu(), gt.cpu(),
            self.num_classes, self.ignore_index,
        )

    # --- NVS Quality ---
    def update_nvs(
        self,
        gt_rgb: Tensor,
        pred_rgb: Tensor,
        valid_mask: Optional[Tensor] = None,
    ) -> None:
        """Per-image PSNR/SSIM/LPIPS. Inputs: [C,H,W] in [0,1]."""
        self._psnr_sum += compute_psnr(gt_rgb, pred_rgb, valid_mask=valid_mask)
        self._ssim_sum += compute_ssim(gt_rgb, pred_rgb, valid_mask=valid_mask)
        self._lpips_sum += compute_lpips(gt_rgb, pred_rgb, valid_mask=valid_mask)
        self._nvs_count += 1

    # --- Depth ---
    def update_depth(
        self,
        pred_depth: Tensor,
        gt_depth: Tensor,
        valid_mask: Optional[Tensor] = None,
    ) -> None:
        m = compute_depth_metrics(gt_depth, pred_depth, valid_mask)
        if math.isnan(m["rmse"]):
            return
        for k, v in m.items():
            self._depth_metrics_accum[k] = self._depth_metrics_accum.get(k, 0.0) + v
        self._depth_count += 1

    # --- Normal ---
    def update_normal(
        self,
        pred_normal: Tensor,
        gt_normal: Tensor,
        valid_mask: Optional[Tensor] = None,
    ) -> None:
        m = compute_normal_metrics(gt_normal, pred_normal, valid_mask)
        if math.isnan(m["mean_ae"]):
            return
        for k, v in m.items():
            self._normal_metrics_accum[k] = self._normal_metrics_accum.get(k, 0.0) + v
        self._normal_count += 1

    # --- Compute ---
    def compute(self) -> Dict[str, float]:
        out: Dict[str, float] = {}

        # 2D semantic
        iou_2d, miou_2d = _iou_from_confusion(self.conf_2d, self.ignore_index)
        out["val/miou_2d"] = miou_2d
        for i, name in enumerate(self.class_names):
            if i < len(iou_2d) and i != self.ignore_index:
                out[f"val/iou_2d/{name}"] = float(iou_2d[i])

        # 3D semantic
        iou_3d, miou_3d = _iou_from_confusion(self.conf_3d, self.ignore_index)
        out["val/miou_3d"] = miou_3d
        for i, name in enumerate(self.class_names):
            if i < len(iou_3d) and i != self.ignore_index:
                out[f"val/iou_3d/{name}"] = float(iou_3d[i])

        # Scene completion (binary: class 0=empty vs classes 1-19=occupied)
        sc = _scene_completion_from_confusion(self.conf_3d, empty_index=0)
        out["val/sc_iou"] = sc["sc_iou"]
        out["val/sc_precision"] = sc["sc_precision"]
        out["val/sc_recall"] = sc["sc_recall"]

        # NVS quality
        if self._nvs_count > 0:
            out["val/psnr"] = self._psnr_sum / self._nvs_count
            out["val/ssim"] = self._ssim_sum / self._nvs_count
            out["val/lpips"] = self._lpips_sum / self._nvs_count
        else:
            out["val/psnr"] = 0.0
            out["val/ssim"] = 0.0
            out["val/lpips"] = 0.0

        # Depth
        if self._depth_count > 0:
            for k, v in self._depth_metrics_accum.items():
                out[f"val/depth_{k}"] = v / self._depth_count
        else:
            for k in ("abs_rel", "sq_rel", "rmse", "rmse_log",
                       "delta_1", "delta_2", "delta_3"):
                out[f"val/depth_{k}"] = 0.0

        # Normal
        if self._normal_count > 0:
            for k, v in self._normal_metrics_accum.items():
                out[f"val/normal_{k}"] = v / self._normal_count
        else:
            for k in ("mean_ae", "median_ae", "pct_11_25", "pct_22_5", "pct_30"):
                out[f"val/normal_{k}"] = 0.0

        return out

    def summary_table(self) -> str:
        """生成论文级指标汇总表 (可直接用于 logger.info)。"""
        out = self.compute()
        lines = ["=" * 72, "Validation Metrics Summary", "=" * 72]

        lines.append(f"  NVS:   PSNR={out['val/psnr']:.2f}  SSIM={out['val/ssim']:.4f}  LPIPS={out['val/lpips']:.4f}")
        lines.append(f"  Sem2D: mIoU={out['val/miou_2d']:.4f}")
        lines.append(f"  Sem3D: mIoU={out['val/miou_3d']:.4f}  SC-IoU={out['val/sc_iou']:.4f}  "
                      f"Prec={out['val/sc_precision']:.4f}  Rec={out['val/sc_recall']:.4f}")

        d = "val/depth_"
        lines.append(f"  Depth: AbsRel={out[d+'abs_rel']:.4f}  SqRel={out[d+'sq_rel']:.4f}  "
                      f"RMSE={out[d+'rmse']:.3f}  RMSElog={out[d+'rmse_log']:.4f}")
        lines.append(f"         δ<1.25={out[d+'delta_1']:.4f}  "
                      f"δ<1.25²={out[d+'delta_2']:.4f}  δ<1.25³={out[d+'delta_3']:.4f}")

        n = "val/normal_"
        lines.append(f"  Norm:  MeanAE={out[n+'mean_ae']:.2f}°  MedianAE={out[n+'median_ae']:.2f}°  "
                      f"<11.25°={out[n+'pct_11_25']:.1f}%  <22.5°={out[n+'pct_22_5']:.1f}%  <30°={out[n+'pct_30']:.1f}%")

        # Per-class 3D IoU table
        iou_3d, _ = _iou_from_confusion(self.conf_3d, self.ignore_index)
        lines.append("-" * 72)
        lines.append("  3D Per-Class IoU:")
        for i, name in enumerate(self.class_names):
            if i < len(iou_3d) and i != self.ignore_index:
                lines.append(f"    {name:25s}: {iou_3d[i]*100:.2f}%")

        lines.append("=" * 72)
        return "\n".join(lines)
