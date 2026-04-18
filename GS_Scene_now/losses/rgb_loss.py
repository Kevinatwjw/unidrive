"""RGB fidelity losses for occupancy-centric Gaussian rendering."""

from __future__ import annotations

from typing import Optional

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
    """Masked RGB fidelity with explicit photo/luma/chroma/anchor components."""

    _ANCHOR_USE_LPIPS: bool = False

    def __init__(
        self,
        lambda_l1: float = 1.0,
        lambda_ssim: float = 0.2,
        lambda_lpips: float = 0.0,
        lambda_luma: float = 0.0,
        lambda_chroma: float = 0.05,
        lambda_anchor: float = 0.2,
        window_size: int = 11,
        chroma_eps: float = 1e-3,
    ) -> None:
        super().__init__()
        self.lambda_l1 = float(lambda_l1)
        self.lambda_ssim = float(lambda_ssim)
        self.lambda_lpips = float(lambda_lpips)
        self.lambda_luma = float(lambda_luma)
        self.lambda_chroma = float(lambda_chroma)
        self.lambda_anchor = float(lambda_anchor)
        self.window_size = int(window_size)
        self.chroma_eps = float(chroma_eps)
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

    def _chroma_loss(self, pred_rgb: Tensor, gt_rgb: Tensor, *, mask: Optional[Tensor]) -> Tensor:
        mask_float, mask_rgb = _ensure_mask(mask, pred_rgb)
        if mask_float is not None and mask_float.sum() <= 0:
            return pred_rgb.new_tensor(0.0)

        denom = mask_rgb.sum().clamp(min=1.0)
        pred_mean = (pred_rgb * mask_rgb).sum() / denom
        gt_mean = (gt_rgb * mask_rgb).sum() / denom
        pred_norm = pred_rgb / pred_mean.clamp(min=self.chroma_eps)
        gt_norm = gt_rgb / gt_mean.clamp(min=self.chroma_eps)
        return _masked_mean(torch.abs(pred_norm - gt_norm), mask_rgb)

    def _luma_loss(self, pred_rgb: Tensor, gt_rgb: Tensor, *, mask: Optional[Tensor]) -> Tensor:
        mask_float, mask_rgb = _ensure_mask(mask, pred_rgb)
        if mask_float is not None and mask_float.sum() <= 0:
            return pred_rgb.new_tensor(0.0)

        coeffs = pred_rgb.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
        pred_luma = (pred_rgb * coeffs).sum(dim=1, keepdim=True)
        gt_luma = (gt_rgb * coeffs).sum(dim=1, keepdim=True)
        luma_mask = mask_rgb[:, :1]
        pred_mean = _masked_mean(pred_luma, luma_mask)
        gt_mean = _masked_mean(gt_luma, luma_mask)
        return torch.abs(pred_mean - gt_mean)

    def forward(
        self,
        pred_rgb: Tensor,
        gt_rgb: Tensor,
        *,
        mask: Optional[Tensor] = None,
        anchor_mask: Optional[Tensor] = None,
        use_lpips: bool = True,
        use_anchor: bool = True,
    ) -> LossBundle:
        loss_photo, photo_logs = self._photo_loss(
            pred_rgb,
            gt_rgb,
            mask=mask,
            use_lpips=use_lpips,
        )
        raw_chroma = self._chroma_loss(pred_rgb, gt_rgb, mask=mask)
        raw_luma = self._luma_loss(pred_rgb, gt_rgb, mask=mask)
        loss_rgb_fidelity = (
            loss_photo
            + self.lambda_luma * raw_luma
            + self.lambda_chroma * raw_chroma
        )

        raw_anchor = pred_rgb.new_tensor(0.0)
        anchor_logs = {
            "raw_l1": pred_rgb.new_tensor(0.0),
            "raw_ssim": pred_rgb.new_tensor(0.0),
            "raw_lpips": pred_rgb.new_tensor(0.0),
            "loss_photo": pred_rgb.new_tensor(0.0),
        }
        if use_anchor and anchor_mask is not None and self.lambda_anchor > 0:
            raw_anchor, anchor_logs = self._photo_loss(
                pred_rgb,
                gt_rgb,
                mask=anchor_mask,
                use_lpips=self._ANCHOR_USE_LPIPS,
            )
            loss_rgb_fidelity = loss_rgb_fidelity + self.lambda_anchor * raw_anchor

        return LossBundle(
            total=loss_rgb_fidelity,
            raw_items={
                "photo": photo_logs["loss_photo"],
                "luma": raw_luma,
                "chroma": raw_chroma,
                "anchor": raw_anchor,
            },
            weighted_items={
                "photo": photo_logs["loss_photo"],
                "luma": self.lambda_luma * raw_luma,
                "chroma": self.lambda_chroma * raw_chroma,
                "anchor": self.lambda_anchor * raw_anchor,
            },
            diagnostics={
                "l1": photo_logs["raw_l1"],
                "ssim": photo_logs["raw_ssim"],
                "lpips": photo_logs["raw_lpips"],
                "anchor_l1": anchor_logs["raw_l1"],
                "anchor_ssim": anchor_logs["raw_ssim"],
                "fidelity": loss_rgb_fidelity,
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
