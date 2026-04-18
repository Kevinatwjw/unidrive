"""深度 warp 几何工具。

从 GaussianOcc/utils/layers.py 提取并适配，支持动态 batch_size。
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class BackprojectDepth(nn.Module):
    """将深度图反投影为 3D 点云。

    与 GaussianOcc 原版不同的是使用函数式像素网格生成，
    不再将 batch_size 硬编码为 buffer，从而支持可变 batch。
    """

    def __init__(self, height: int, width: int):
        super().__init__()
        self.height = height
        self.width = width

        meshgrid = np.meshgrid(range(width), range(height), indexing="xy")
        id_coords = np.stack(meshgrid, axis=0).astype(np.float32)  # [2, H, W]
        pix_coords = np.concatenate(
            [id_coords, np.ones((1, height, width), dtype=np.float32)], axis=0
        )  # [3, H, W]
        self.register_buffer(
            "pix_coords",
            torch.from_numpy(pix_coords).reshape(1, 3, height * width),
            persistent=False,
        )

    def forward(self, depth: torch.Tensor, inv_K: torch.Tensor) -> torch.Tensor:
        """
        Args:
            depth: [B, 1, H, W]
            inv_K: [B, 4, 4] 或 [B, 3, 3]

        Returns:
            cam_points: [B, 4, H*W] 齐次坐标
        """
        B = depth.shape[0]
        inv_K_33 = inv_K[:, :3, :3] if inv_K.shape[-1] == 4 else inv_K

        # pix_coords 为 fp32 buffer；对齐到 depth dtype，避免 bf16/fp16 训练时
        # matmul 因 fp32 buffer 自动提升为 fp32，产生意外的类型不一致。
        pix = self.pix_coords.to(dtype=depth.dtype).expand(B, -1, -1)  # [B, 3, H*W]
        cam_points = torch.matmul(inv_K_33, pix)  # [B, 3, H*W]
        cam_points = depth.view(B, 1, -1) * cam_points
        ones = torch.ones(B, 1, self.height * self.width, device=depth.device, dtype=depth.dtype)
        cam_points = torch.cat([cam_points, ones], dim=1)  # [B, 4, H*W]
        return cam_points


class Project3D(nn.Module):
    """将 3D 点投影到目标相机获取像素坐标。"""

    def __init__(self, height: int, width: int, eps: float = 1e-7):
        super().__init__()
        self.height = height
        self.width = width
        self.eps = eps

    def forward(
        self, points: torch.Tensor, K: torch.Tensor, T: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            points: [B, 4, H*W]
            K: [B, 4, 4] 目标相机内参
            T: [B, 4, 4] source→target 变换矩阵

        Returns:
            pix_coords: [B, H, W, 2] 归一化到 [-1, 1] 的采样坐标
        """
        P = torch.matmul(K, T)[:, :3, :]  # [B, 3, 4]
        cam_points = torch.matmul(P, points)  # [B, 3, H*W]

        pix_coords = cam_points[:, :2, :] / (cam_points[:, 2:3, :] + self.eps)
        pix_coords = pix_coords.view(-1, 2, self.height, self.width)
        pix_coords = pix_coords.permute(0, 2, 3, 1)  # [B, H, W, 2]

        pix_coords[..., 0] /= self.width - 1
        pix_coords[..., 1] /= self.height - 1
        pix_coords = (pix_coords - 0.5) * 2
        return pix_coords
