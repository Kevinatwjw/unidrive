"""深度 warp 光度一致性损失。

基于 GaussianOcc 的 depth-warp reprojection loss，
利用渲染深度将当前帧 RGB warp 到相邻帧，通过 SSIM+L1 间接监督深度。

参考:
- GaussianOcc (runner.py): generate_images_pred + compute_reprojection_loss
- Monodepth2: SSIM + auto-masking
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .warp_utils import BackprojectDepth, Project3D


class SSIM(nn.Module):
    """SSIM 损失（来自 GaussianOcc/Monodepth2）。"""

    def __init__(self):
        super().__init__()
        self.mu_x_pool = nn.AvgPool2d(3, 1)
        self.mu_y_pool = nn.AvgPool2d(3, 1)
        self.sig_x_pool = nn.AvgPool2d(3, 1)
        self.sig_y_pool = nn.AvgPool2d(3, 1)
        self.sig_xy_pool = nn.AvgPool2d(3, 1)
        self.refl = nn.ReflectionPad2d(1)
        self.C1 = 0.01 ** 2
        self.C2 = 0.03 ** 2

    def forward(self, x: Tensor, y: Tensor) -> Tensor:
        x = self.refl(x)
        y = self.refl(y)

        mu_x = self.mu_x_pool(x)
        mu_y = self.mu_y_pool(y)

        sigma_x = self.sig_x_pool(x ** 2) - mu_x ** 2
        sigma_y = self.sig_y_pool(y ** 2) - mu_y ** 2
        sigma_xy = self.sig_xy_pool(x * y) - mu_x * mu_y

        SSIM_n = (2 * mu_x * mu_y + self.C1) * (2 * sigma_xy + self.C2)
        SSIM_d = (mu_x ** 2 + mu_y ** 2 + self.C1) * (sigma_x + sigma_y + self.C2)

        return torch.clamp((1 - SSIM_n / SSIM_d) / 2, 0, 1)


class DepthWarpPhotometricLoss(nn.Module):
    """深度 Warp 光度损失。

    通过渲染深度 + 相机位姿 将当前帧 GT RGB warp 到相邻帧,
    然后与相邻帧 GT RGB 做 SSIM+L1,间接为深度提供稠密梯度。

    数据流:
        render_depth + inv_K_src → 3D 点 → T_src2tgt → K_tgt → 像素坐标
        → grid_sample(tgt_rgb) → warped_rgb
        L = 0.85 * SSIM(warped_rgb, src_rgb) + 0.15 * L1(warped_rgb, src_rgb)

    Auto-masking (Monodepth2):
        静态区域 / 遮挡区域的 identity reprojection loss > warp loss,
        自动排除这些像素的梯度贡献。
    """

    def __init__(
        self,
        height: int = 448,
        width: int = 784,
        ssim_weight: float = 0.85,
        auto_mask: bool = True,
    ):
        super().__init__()
        self.ssim_weight = ssim_weight
        self.auto_mask = auto_mask
        self.height = height
        self.width = width

        self.backproject = BackprojectDepth(height, width)
        self.project = Project3D(height, width)
        self.ssim = SSIM()

    def compute_reprojection_loss(self, pred: Tensor, target: Tensor) -> Tensor:
        """SSIM + L1 reprojection loss, output [B, 1, H, W]."""
        abs_diff = torch.abs(target - pred)
        l1_loss = abs_diff.mean(1, True)
        ssim_loss = self.ssim(pred, target).mean(1, True)
        return self.ssim_weight * ssim_loss + (1 - self.ssim_weight) * l1_loss

    def forward(
        self,
        render_depth: Tensor,
        src_rgb: Tensor,
        tgt_rgb: Tensor,
        inv_K_src: Tensor,
        K_tgt: Tensor,
        T_src2tgt: Tensor,
    ) -> Tensor:
        """
        Args:
            render_depth: [B, 1, H, W] 渲染深度
            src_rgb: [B, 3, H, W] 当前视角 GT RGB
            tgt_rgb: [B, 3, H, W] 目标视角 GT RGB
            inv_K_src: [B, 4, 4] 源相机逆内参
            K_tgt: [B, 4, 4] 目标相机内参
            T_src2tgt: [B, 4, 4] 源→目标位姿变换

        Returns:
            loss: 标量
        """
        cam_points = self.backproject(render_depth, inv_K_src)
        pix_coords = self.project(cam_points, K_tgt, T_src2tgt)

        warped_rgb = F.grid_sample(
            tgt_rgb, pix_coords, padding_mode="border", align_corners=True
        )

        reprojection_loss = self.compute_reprojection_loss(warped_rgb, src_rgb)

        if self.auto_mask:
            identity_loss = self.compute_reprojection_loss(tgt_rgb, src_rgb)
            identity_loss += torch.randn_like(identity_loss) * 1e-5
            combined = torch.cat([identity_loss, reprojection_loss], dim=1)
            to_optimise, _ = torch.min(combined, dim=1)
        else:
            to_optimise = reprojection_loss.squeeze(1)

        return to_optimise.mean()
