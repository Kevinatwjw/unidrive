"""
Metrics utilities for validation/monitor in GS rendering.
Compatible with train.py / multi_cam_loss.py tensor shapes.
"""
from __future__ import annotations
from math import exp
from typing import Dict, Optional, Tuple
import torch
import torch.nn.functional as F
from torch.autograd import Variable
from lpips import LPIPS

try:
    from diff_gaussian_rasterization._C import fusedssim, fusedssim_backward
except Exception:
    fusedssim = None
    fusedssim_backward = None



C1 = 0.01 ** 2
C2 = 0.03 ** 2


class FusedSSIMMap(torch.autograd.Function):
    @staticmethod
    def forward(ctx, C1, C2, img1, img2):
        ssim_map = fusedssim(C1, C2, img1, img2)
        ctx.save_for_backward(img1.detach(), img2)
        ctx.C1 = C1
        ctx.C2 = C2
        return ssim_map

    @staticmethod
    def backward(ctx, opt_grad):
        img1, img2 = ctx.saved_tensors
        C1, C2 = ctx.C1, ctx.C2
        grad = fusedssim_backward(C1, C2, img1, img2, opt_grad)
        return None, None, grad, None


def l1_loss(pred, gt):
    return torch.abs(pred - gt).mean()


def l2_loss(pred, gt):
    return ((pred - gt) ** 2).mean()


def gaussian(window_size, sigma):
    gauss = torch.Tensor(
        [exp(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2)) for x in range(window_size)]
    )
    return gauss / gauss.sum()


def create_window(window_size, channel):
    _1d_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2d_window = _1d_window.mm(_1d_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = Variable(_2d_window.expand(channel, 1, window_size, window_size).contiguous())
    return window


def ssim(img1, img2, window_size=11, size_average=True):
    channel = img1.size(-3)
    window = create_window(window_size, channel)
    if img1.is_cuda:
        window = window.cuda(img1.get_device())
    window = window.type_as(img1)
    return _ssim(img1, img2, window, window_size, channel, size_average)


def _ssim(img1, img2, window, window_size, channel, size_average=True):
    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / (
        (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
    )

    if size_average:
        return ssim_map.mean()
    return ssim_map.mean(1).mean(1).mean(1)


def fast_ssim(img1, img2):
    if fusedssim is None or fusedssim_backward is None:
        return ssim(img1, img2)
    ssim_map = FusedSSIMMap.apply(C1, C2, img1, img2)
    return ssim_map.mean()


def mse(img1, img2):
    return ((img1 - img2) ** 2).view(img1.shape[0], -1).mean(1, keepdim=True)


def psnr(img1, img2, eps=1e-10):
    mse_val = ((img1 - img2) ** 2).view(img1.shape[0], -1).mean(1, keepdim=True)
    mse_val = torch.clamp(mse_val, min=eps)
    return 20 * torch.log10(1.0 / torch.sqrt(mse_val))


def _flatten_images(pred, gt) -> Tuple[torch.Tensor, torch.Tensor]:
    # 支持 [B,T,V,3,H,W] / [B,V,3,H,W] / [T,V,3,H,W] / [N,3,H,W]
    if pred.dim() == 6:
        b, t, v, c, h, w = pred.shape
        pred = pred.view(b*t*v, c, h, w)
        gt   = gt.view(b*t*v, c, h, w)
    elif pred.dim() == 5:
        b, v, c, h, w = pred.shape
        pred = pred.view(b*v, c, h, w)
        gt   = gt.view(b*v, c, h, w)
    return pred, gt


class MetricComputer:
    """Compute L1/PSNR/SSIM/LPIPS for validation/monitor."""

    def __init__(
        self,
        device: Optional[torch.device] = None,
        use_lpips: bool = True,
        lpips_net: str = "vgg",
        use_fused_ssim: bool = True,
    ) -> None:
        self.device = device
        self.use_fused_ssim = use_fused_ssim
        self.lpips = None
        if use_lpips and LPIPS is not None:
            self.lpips = LPIPS(net=lpips_net).eval()
            if device is not None:
                self.lpips = self.lpips.to(device)

    def to(self, device: torch.device) -> "MetricComputer":
        self.device = device
        if self.lpips is not None:
            self.lpips = self.lpips.to(device)
        return self

    @torch.no_grad()
    def __call__(self, pred, gt, clamp: bool = True) -> Dict[str, float]:
        # pred/gt: [B, V, 3, H, W] or [T, V, 3, H, W] or [N, 3, H, W]
        if clamp:
            pred = pred.clamp(0.0, 1.0)
            gt = gt.clamp(0.0, 1.0)

        pred, gt = _flatten_images(pred, gt)
        if self.device is not None:
            pred = pred.to(self.device)
            gt = gt.to(self.device)

        metrics = {}
        metrics["l1"] = l1_loss(pred, gt).item()
        metrics["psnr"] = psnr(pred, gt).mean().item()
        if self.use_fused_ssim and fusedssim is not None:
            metrics["ssim"] = fast_ssim(pred, gt).item()
        else:
            metrics["ssim"] = ssim(pred, gt).item()

        if self.lpips is not None:
            metrics["lpips"] = self.lpips(pred, gt, normalize=True).mean().item()
        else:
            metrics["lpips"] = float("nan")

        return metrics


def should_compute(global_step: int, interval: int) -> bool:
    return interval > 0 and (global_step % interval == 0)


def _run_basic_tests() -> None:
    # 基础可用性测试：不依赖 fusedssim 或 LPIPS 的可选安装
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pred = torch.rand(2, 6, 3, 32, 32, device=device)
    gt = torch.rand(2, 6, 3, 32, 32, device=device)

    metrics = MetricComputer(device=device, use_lpips=False, use_fused_ssim=False)
    out = metrics(pred, gt)
    assert "l1" in out and "psnr" in out and "ssim" in out and "lpips" in out
    assert torch.isfinite(torch.tensor(out["l1"]))
    assert torch.isfinite(torch.tensor(out["psnr"]))
    assert torch.isfinite(torch.tensor(out["ssim"]))

    # 快速接口测试
    pred_flat, gt_flat = _flatten_images(pred, gt)
    _ = l1_loss(pred_flat, gt_flat)
    _ = l2_loss(pred_flat, gt_flat)
    _ = psnr(pred_flat, gt_flat)
    _ = ssim(pred_flat, gt_flat)
    _ = fast_ssim(pred_flat, gt_flat)


if __name__ == "__main__":
    _run_basic_tests()
