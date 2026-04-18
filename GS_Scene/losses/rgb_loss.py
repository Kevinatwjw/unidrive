"""RGB fidelity losses for occupancy-centric Gaussian rendering."""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
from torch import Tensor

from .bundle import LossBundle
from .functional import masked_ssim


def _ensure_mask(mask: Optional[Tensor], reference: Tensor) -> tuple[Optional[Tensor], Tensor]:
    if mask is None:
        return None, torch.ones_like(reference)
    if mask.dim() == 3:
        mask = mask.unsqueeze(1)
    mask = mask.float()
    return mask, mask.expand_as(reference)


def _masked_mean(value: Tensor, mask_rgb: Tensor) -> Tensor:
    denom = mask_rgb.sum().clamp(min=1.0)
    return (value * mask_rgb).sum() / denom


class RGBReconstructionLoss(nn.Module):
    """Masked RGB fidelity with a single photometric reconstruction path."""

    def __init__(
        self,
        lambda_l1: float = 1.0,
        lambda_ssim: float = 0.2,
        lambda_lpips: float = 0.0,
        window_size: int = 11,
    ) -> None:
        super().__init__()
        self.lambda_l1 = float(lambda_l1)
        self.lambda_ssim = float(lambda_ssim)
        self.lambda_lpips = float(lambda_lpips)
        self.window_size = int(window_size)
        self._perceptual: Optional[PerceptualLoss] = None

    def _ensure_perceptual(self, device: torch.device) -> "PerceptualLoss":
        if self._perceptual is None:
            self._perceptual = PerceptualLoss(weight=1.0)
        self._perceptual._load_lpips(device)
        return self._perceptual

    def _photo_loss(
        self,
        pred_rgb: Tensor,
        gt_rgb: Tensor,
        *,
        mask: Optional[Tensor],
        use_lpips: bool,
    ) -> tuple[Tensor, Dict[str, Tensor]]:
        mask_float, mask_rgb = _ensure_mask(mask, pred_rgb)
        if mask_float is not None and mask_float.sum() <= 0:
            zero = pred_rgb.new_tensor(0.0)
            return zero, {
                "raw_l1": zero,
                "raw_ssim": zero,
                "raw_lpips": zero,
                "loss_photo": zero,
            }

        raw_l1 = _masked_mean(torch.abs(pred_rgb - gt_rgb), mask_rgb)
        ssim_val = masked_ssim(
            pred_rgb,
            gt_rgb,
            mask=mask_float,
            window_size=self.window_size,
        )
        raw_ssim = 1.0 - ssim_val

        raw_lpips = pred_rgb.new_tensor(0.0)
        if use_lpips and self.lambda_lpips > 0:
            perc = self._ensure_perceptual(pred_rgb.device)
            pred_masked = pred_rgb * mask_rgb
            gt_masked = gt_rgb * mask_rgb
            raw_lpips = perc(pred_masked, gt_masked)

        loss_photo = (
            self.lambda_l1 * raw_l1
            + self.lambda_ssim * raw_ssim
            + (self.lambda_lpips * raw_lpips if use_lpips else 0.0)
        )
        return loss_photo, {
            "raw_l1": raw_l1,
            "raw_ssim": raw_ssim,
            "raw_lpips": raw_lpips,
            "loss_photo": loss_photo,
        }

    def forward(
        self,
        pred_rgb: Tensor,
        gt_rgb: Tensor,
        *,
        mask: Optional[Tensor] = None,
        use_lpips: bool = True,
    ) -> LossBundle:
        loss_photo, photo_logs = self._photo_loss(
            pred_rgb,
            gt_rgb,
            mask=mask,
            use_lpips=use_lpips,
        )

        return LossBundle(
            total=loss_photo,
            raw_items={
                "photo": photo_logs["loss_photo"],
            },
            weighted_items={
                "photo": photo_logs["loss_photo"],
            },
            diagnostics={
                "l1": photo_logs["raw_l1"],
                "ssim": photo_logs["raw_ssim"],
                "lpips": photo_logs["raw_lpips"],
                "fidelity": loss_photo,
            },
        )


class PerceptualLoss(nn.Module):
    """LPIPS loss wrapper with lazy initialization."""

    def __init__(
        self,
        weight: float = 1.0,
        net: str = "vgg",
    ) -> None:
        super().__init__()
        self.weight = weight
        self._lpips = None
        self._net = net

    def _load_lpips(self, device: torch.device) -> None:
        if self._lpips is not None:
            return

        try:
            from lpips import LPIPS
        except ImportError as exc:
            raise ImportError("PerceptualLoss requires lpips: pip install lpips") from exc

        import warnings

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning)
            warnings.filterwarnings("ignore", category=FutureWarning)
            self._lpips = LPIPS(net=self._net).to(device)
        self._lpips.eval()
        for param in self._lpips.parameters():
            param.requires_grad = False

    def forward(self, pred: Tensor, target: Tensor) -> Tensor:
        self._load_lpips(pred.device)
        loss = self._lpips(pred, target, normalize=True)
        return self.weight * loss.mean()
