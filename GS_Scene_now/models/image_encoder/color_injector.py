"""首帧 RGB 到多帧体素的颜色注入器。

将首帧 6 视角 RGB/特征投影到各帧体素的物理坐标上。
对于 t>0 帧的体素，先通过 ego2global 变换到首帧坐标系再投影。

显存优化：逐视角 + 分块 grid_sample，避免一次分配 V×C×M 巨张量。

参考:
- DGGT Projector: 3D→2D 投影 + grid_sample 采样
- SplatVoxel: 跨帧 Fuse-and-Refine
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .projector import Projector

_CHUNK_SIZE = 65536


class MultiFrameColorInjector(nn.Module):
    """首帧 RGB 到多帧体素的颜色注入器。

    数据流:
        对每帧 t 的体素:
            xyz_ego_t → ego2global[t] → xyz_global
            xyz_global → inv(ego2global[0]) → xyz_ego_0 (首帧坐标系)
            投影到首帧 6 相机 → 采样 RGB + 采样特征
            计算可见性掩码
    """

    def __init__(self, img_dim: int = 1024, chunk_size: int = _CHUNK_SIZE):
        super().__init__()
        self.projector = Projector()
        self.img_dim = img_dim
        self.chunk_size = chunk_size

    @staticmethod
    def _map_to_reference_frame(
        xyz_flat: torch.Tensor,
        ego2global: torch.Tensor,
        ego2global_0_inv: torch.Tensor,
        batch_idx: int,
        time_idx: int,
    ) -> torch.Tensor:
        """Map source-frame points into the anchor-frame ego coordinates."""
        if time_idx <= 0:
            return xyz_flat

        xyz_h = torch.cat(
            [xyz_flat, torch.ones_like(xyz_flat[:, :1])], dim=-1,
        )
        xyz_global = (ego2global[batch_idx, time_idx] @ xyz_h.T).T[:, :3]
        xyz_global_h = torch.cat(
            [xyz_global, torch.ones_like(xyz_global[:, :1])], dim=-1,
        )
        return (ego2global_0_inv[batch_idx] @ xyz_global_h.T).T[:, :3]

    def forward(
        self,
        ref_images: torch.Tensor,
        ref_cameras: torch.Tensor,
        ref_intrinsics: torch.Tensor,
        ref_sky_masks: torch.Tensor | None,
        img_feat_2d: torch.Tensor,
        voxel_xyz: torch.Tensor,
        batch_idxs: torch.Tensor,
        ego2global: torch.Tensor,
        T: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            ref_images:     [B, 6, 3, H, W] 首帧 RGB
            ref_cameras:    [B, 6, 4, 4] 首帧 w2c 矩阵
            ref_intrinsics: [B, 6, 4, 4] 首帧内参 (4x4)
            img_feat_2d:    [B, 6, H_p, W_p, C] 编码后的图像特征
            voxel_xyz:      [N_total, K, 3] 各帧体素的物理坐标
            batch_idxs:     [N_total] 帧索引 (0..B*T-1)
            ego2global:     [B, T, 4, 4] 各帧 ego→global 变换
            T:              每个 batch 的帧数

        Returns:
            sampled_rgb:     [N_total, K, 3]
            sampled_feat:    [N_total, K, C_img]
            visibility_mask: [N_total, K, 1]
        """
        sampled_rgb, visibility_mask = self.sample_rgb_and_mask(
            ref_images=ref_images,
            ref_cameras=ref_cameras,
            ref_intrinsics=ref_intrinsics,
            ref_sky_masks=ref_sky_masks,
            voxel_xyz=voxel_xyz,
            batch_idxs=batch_idxs,
            ego2global=ego2global,
            T=T,
        )
        sampled_feat = self.sample_projected_features(
            ref_cameras=ref_cameras,
            ref_intrinsics=ref_intrinsics,
            img_feat_2d=img_feat_2d,
            ref_sky_masks=ref_sky_masks,
            voxel_xyz=voxel_xyz,
            batch_idxs=batch_idxs,
            ego2global=ego2global,
            image_hw=(ref_images.shape[-2], ref_images.shape[-1]),
            T=T,
        )
        return sampled_rgb, sampled_feat, visibility_mask

    def sample_rgb_and_mask(
        self,
        ref_images: torch.Tensor,
        ref_cameras: torch.Tensor,
        ref_intrinsics: torch.Tensor,
        ref_sky_masks: torch.Tensor | None,
        voxel_xyz: torch.Tensor,
        batch_idxs: torch.Tensor,
        ego2global: torch.Tensor,
        T: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample RGB priors and visibility only, keeping the heavy feature path separate."""
        B = ref_images.shape[0]
        N, K, _ = voxel_xyz.shape
        device = voxel_xyz.device
        dtype = voxel_xyz.dtype

        sampled_rgb = torch.zeros(N, K, 3, device=device, dtype=dtype)
        visibility_mask = torch.zeros(N, K, 1, device=device, dtype=dtype)
        ego2global_0_inv = torch.inverse(ego2global[:, 0])

        for b in range(B):
            for t in range(T):
                fi = b * T + t
                voxel_mask = batch_idxs == fi
                if not voxel_mask.any():
                    continue

                xyz_t = voxel_xyz[voxel_mask]
                n_t = xyz_t.shape[0]
                xyz_ref = self._map_to_reference_frame(
                    xyz_t.reshape(-1, 3), ego2global, ego2global_0_inv, b, t,
                )
                rgb_out, proj_mask = self._sample_rgb_chunked(
                    xyz_ref,
                    ref_images[b],
                    ref_cameras[b],
                    ref_intrinsics[b],
                    None if ref_sky_masks is None else ref_sky_masks[b],
                )
                vis = proj_mask.to(dtype=dtype).unsqueeze(-1)
                sampled_rgb[voxel_mask] = rgb_out.to(dtype=dtype).reshape(n_t, K, 3)
                visibility_mask[voxel_mask] = vis.reshape(n_t, K, 1)

        return sampled_rgb, visibility_mask

    def sample_projected_features(
        self,
        ref_cameras: torch.Tensor,
        ref_intrinsics: torch.Tensor,
        img_feat_2d: torch.Tensor,
        ref_sky_masks: torch.Tensor | None,
        voxel_xyz: torch.Tensor,
        batch_idxs: torch.Tensor,
        ego2global: torch.Tensor,
        image_hw: tuple[int, int],
        T: int = 1,
    ) -> torch.Tensor:
        """Sample projected image features for only the current voxel chunk."""
        B = img_feat_2d.shape[0]
        N, K, _ = voxel_xyz.shape
        device = voxel_xyz.device
        dtype = voxel_xyz.dtype
        H_orig, W_orig = image_hw

        sampled_feat = torch.zeros(N, K, self.img_dim, device=device, dtype=dtype)
        ego2global_0_inv = torch.inverse(ego2global[:, 0])

        for b in range(B):
            for t in range(T):
                fi = b * T + t
                voxel_mask = batch_idxs == fi
                if not voxel_mask.any():
                    continue

                xyz_t = voxel_xyz[voxel_mask]
                n_t = xyz_t.shape[0]
                xyz_ref = self._map_to_reference_frame(
                    xyz_t.reshape(-1, 3), ego2global, ego2global_0_inv, b, t,
                )
                feat_out = self._sample_features_chunked(
                    xyz_ref,
                    img_feat_2d[b],
                    ref_cameras[b],
                    ref_intrinsics[b],
                    None if ref_sky_masks is None else ref_sky_masks[b],
                    H_orig,
                    W_orig,
                )
                sampled_feat[voxel_mask] = feat_out.to(dtype=dtype).reshape(n_t, K, self.img_dim)

        return sampled_feat

    # ------------------------------------------------------------------
    # 逐视角 + 分块的 RGB 采样
    # ------------------------------------------------------------------
    def _sample_rgb_chunked(
        self,
        xyz: torch.Tensor,
        images: torch.Tensor,
        cameras: torch.Tensor,
        intrinsics: torch.Tensor,
        sky_masks: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """从首帧 6 视角 RGB 采样颜色（逐视角分块，省显存）。

        Returns:
            rgb_full: [M, 3]
            proj_mask: [M] bool
        """
        V, _, h, w = images.shape
        M = xyz.shape[0]
        device, dtype = xyz.device, xyz.dtype

        rgb_sum = torch.zeros(M, 3, device=device, dtype=torch.float32)
        vis_count = torch.zeros(M, 1, device=device, dtype=torch.float32)

        for v in range(V):
            cam_v = cameras[v:v+1]          # [1, 4, 4]
            intr_v = intrinsics[v:v+1]      # [1, 4, 4]
            img_v = images[v:v+1]           # [1, 3, h, w]
            sky_v = None
            if sky_masks is not None:
                sky_v = sky_masks[v:v+1].unsqueeze(1).float()

            for start in range(0, M, self.chunk_size):
                end = min(start + self.chunk_size, M)
                xyz_chunk = xyz[start:end]

                pix, front, _ = self.projector.compute_projections(
                    xyz_chunk, cam_v, intr_v.clone()
                )  # pix: [1, C, 2], front: [1, C]

                ib = self.projector.inbound(pix, h, w)       # [1, C]
                norm_pix = self.projector.normalize(pix, h, w)  # [1, C, 2]
                norm_pix = norm_pix.unsqueeze(1)                # [1, 1, C, 2]
                non_sky = torch.ones_like(front, dtype=torch.bool)
                if sky_v is not None:
                    sampled_sky = F.grid_sample(sky_v, norm_pix, align_corners=False)
                    sampled_sky = sampled_sky.squeeze(2).squeeze(1)  # [1, C]
                    non_sky = sampled_sky <= 0.5
                valid = (ib & front & non_sky).float()         # [1, C]

                sampled = F.grid_sample(img_v, norm_pix, align_corners=False)
                sampled = sampled.squeeze(2).permute(2, 0, 1).squeeze(1)  # [C, 3]

                mask_c = valid.squeeze(0)  # [C]
                rgb_sum[start:end] += (sampled * mask_c.unsqueeze(-1)).float()
                vis_count[start:end] += mask_c.unsqueeze(-1).float()

        vis_count_safe = vis_count.clamp(min=1.0)
        rgb_mean = rgb_sum / vis_count_safe

        proj_mask = vis_count.squeeze(-1) > 0
        rgb_full = torch.zeros(M, 3, device=device, dtype=dtype)
        rgb_full[proj_mask] = rgb_mean[proj_mask].to(dtype=dtype)

        return rgb_full, proj_mask

    # ------------------------------------------------------------------
    # 逐视角 + 分块的特征采样（解决 OOM 的关键）
    # ------------------------------------------------------------------
    def _sample_features_chunked(
        self,
        xyz: torch.Tensor,
        img_feat_2d: torch.Tensor,
        cameras: torch.Tensor,
        intrinsics: torch.Tensor,
        sky_masks: torch.Tensor | None,
        H_orig: int,
        W_orig: int,
    ) -> torch.Tensor:
        """从 2D 图像特征图上采样（逐视角 + 分块）。

        原始实现 F.grid_sample([V, C, H_p, W_p], [V, 1, M, 2]) 会一次
        分配 V×C×M 的张量（V=6, C=1024 时极易 OOM）。
        改为逐视角 + 分块累加，峰值显存从 V*C*M 降到 C*chunk_size。

        Args:
            img_feat_2d: [V, H_p, W_p, C]

        Returns:
            feat_mean: [M, C]
        """
        V, H_p, W_p, C = img_feat_2d.shape
        M = xyz.shape[0]
        device, dtype = xyz.device, xyz.dtype

        scale_h = H_p / H_orig
        scale_w = W_p / W_orig

        feat_sum = torch.zeros(M, C, device=device, dtype=torch.float32)
        vis_count = torch.zeros(M, 1, device=device, dtype=torch.float32)

        for v in range(V):
            feat_v = img_feat_2d[v].permute(2, 0, 1).unsqueeze(0)  # [1, C, H_p, W_p]
            cam_v = cameras[v:v+1]       # [1, 4, 4]
            intr_v = intrinsics[v:v+1]   # [1, 4, 4]
            sky_v = None
            if sky_masks is not None:
                sky_v = sky_masks[v:v+1].unsqueeze(1).float()

            for start in range(0, M, self.chunk_size):
                end = min(start + self.chunk_size, M)
                xyz_chunk = xyz[start:end]

                pix, front, _ = self.projector.compute_projections(
                    xyz_chunk, cam_v, intr_v.clone()
                )  # pix: [1, C_pts, 2], front: [1, C_pts]

                pix_scaled = pix.clone()
                pix_scaled[..., 0] *= scale_w
                pix_scaled[..., 1] *= scale_h

                ib = self.projector.inbound(pix_scaled, H_p, W_p)
                norm_pix = self.projector.normalize(pix_scaled, H_p, W_p)
                norm_pix = norm_pix.unsqueeze(1)  # [1, 1, C_pts, 2]
                non_sky = torch.ones_like(front, dtype=torch.bool)
                if sky_v is not None:
                    norm_pix_orig = self.projector.normalize(pix, H_orig, W_orig).unsqueeze(1)
                    sampled_sky = F.grid_sample(sky_v, norm_pix_orig, align_corners=False)
                    sampled_sky = sampled_sky.squeeze(2).squeeze(1)
                    non_sky = sampled_sky <= 0.5
                valid = (ib & front & non_sky).float()  # [1, C_pts]

                sampled = F.grid_sample(feat_v, norm_pix, align_corners=False)
                sampled = sampled.squeeze(2).permute(2, 0, 1).squeeze(1)  # [C_pts, C]

                mask_c = valid.squeeze(0)  # [C_pts]
                feat_sum[start:end] += (sampled * mask_c.unsqueeze(-1)).float()
                vis_count[start:end] += mask_c.unsqueeze(-1).float()

        vis_count_safe = vis_count.clamp(min=1.0)
        feat_mean = (feat_sum / vis_count_safe).to(dtype=dtype)

        return feat_mean
