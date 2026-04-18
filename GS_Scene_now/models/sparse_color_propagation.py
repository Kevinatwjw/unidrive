"""稀疏卷积 RGB 特征传播模块。

在 3D 体素空间中通过稀疏卷积传播 RGB/颜色特征，
让不可见体素从可见邻居获得近似颜色先验。

Open-source reuse references:
- SCPNet:
  https://github.com/SCPNet/Codes-for-SCPNet
- GaussianFormer:
  https://github.com/huang-yh/GaussianFormer

工作原理:
    ColorInjector 输出 sampled_rgb [N, K, 3] 和 vis_mask [N, K, 1]。
    对于不可见体素 (vis_mask 全零)，其 sampled_rgb 也是零。
    本模块将每个体素的 K 个 query RGB 聚合为体素级表示 [N, 3]，
    通过 2 层 3x3x3 SubMConv3d 在所有非空体素间传播信息，
    然后将传播后的颜色回填到不可见体素的 sampled_rgb。

    SubMConv3d 的原因：OCC 输入已包含场景中所有非空体素。
    不可见体素只是缺乏 RGB 信息但空间上已存在于稀疏张量中。
    SubMConv3d 在已有位置上卷积，让有 RGB 信息的体素向
    相邻的无 RGB 信息体素扩散。不创建新的稀疏位置，计算高效。

参考文献:
    - SCPNet (CVPR 2023): Multi-Path Blocks 稀疏卷积传播语义到未观测区域
      https://github.com/SCPNet/Codes-for-SCPNet
    - GaussianFormer (ECCV 2024): sparse conv + cross-attention 构建 3D 表征
      https://github.com/huang-yh/GaussianFormer
    - S3CNet (CoRL 2021): 稀疏卷积高效完成大规模 3D 场景特征补全

spconv 2.x API (与 SparseEncoderSpconv 一致):
    - 坐标格式: [batch_idx, z, y, x]
    - spconv.SubMConv3d: 子流形卷积
    - spconv.SparseConvTensor: 稀疏张量容器
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn

try:
    import spconv.pytorch as spconv
except ImportError:
    spconv = None


class _PropResBlock(nn.Module):
    """传播用 spconv 残差块。

    结构与 SparseEncoderSpconv._SpconvResBlock 一致:
    https://github.com/SCPNet/Codes-for-SCPNet/blob/main/network/cylinder_fea_generator.py
    SCPNet Multi-Path Block 使用相同的 SubMConv3d + BN + ReLU + 残差连接模式。
    """

    def __init__(self, channels: int, kernel_size: int, indice_key: str):
        super().__init__()
        p = kernel_size // 2
        self.conv1 = spconv.SubMConv3d(
            channels, channels,
            kernel_size=kernel_size, padding=p, bias=False,
            indice_key=indice_key,
        )
        self.bn1 = nn.BatchNorm1d(channels)
        self.act = nn.LeakyReLU(0.1, inplace=True)
        self.conv2 = spconv.SubMConv3d(
            channels, channels,
            kernel_size=kernel_size, padding=p, bias=False,
            indice_key=indice_key,
        )
        self.bn2 = nn.BatchNorm1d(channels)

    def forward(self, x: "spconv.SparseConvTensor") -> "spconv.SparseConvTensor":
        identity = x
        out = self.conv1(x)
        out = out.replace_feature(self.bn1(out.features))
        out = out.replace_feature(self.act(out.features))
        out = self.conv2(out)
        out = out.replace_feature(self.bn2(out.features))
        out = out.replace_feature(out.features + identity.features)
        out = out.replace_feature(self.act(out.features))
        return out


class SparseColorPropagation(nn.Module):
    """稀疏卷积 3D RGB 特征传播。

    将可见体素的 RGB 先验通过 3D 稀疏卷积传播到不可见体素。

    流程:
        1. 体素级聚合: sampled_rgb [N,K,3] × vis_mask → voxel_rgb [N,3]
        2. 拼接 visibility: [N, 3+1] = [rgb, vis_flag]
        3. spconv SubMConv3d 残差块 × num_blocks 传播
        4. 输出 propagated_rgb [N, 3]
        5. 混合: visible 体素保留原值，invisible 体素用传播值

    参数量估计 (hidden=32, num_blocks=2):
        input_proj: (4→32) = ~128
        2 × ResBlock: 2 × (32×32×27 × 2) ≈ ~110K
        output_proj: (32→3) = ~96
        总计: ~0.11M 参数, ~80-100MB 显存增量
    """

    def __init__(
        self,
        color_dim: int = 3,
        hidden_dim: int = 32,
        num_blocks: int = 2,
        kernel_size: int = 3,
        delta_max: float = 1.25,
        support_floor: float = 0.0,
        support_scale: float = 1.0,
    ):
        super().__init__()
        if spconv is None:
            raise ImportError(
                "spconv is required for SparseColorPropagation. "
                "Install: pip install spconv-cu12x"
            )
        self.color_dim = color_dim
        self.delta_max = float(delta_max)
        self.support_floor = float(support_floor)
        self.support_scale = float(support_scale)

        self.input_proj = spconv.SparseSequential(
            spconv.SubMConv3d(
                color_dim + 1, hidden_dim,
                kernel_size=1, bias=False,
                indice_key="cprop_in",
            ),
            nn.BatchNorm1d(hidden_dim),
            nn.LeakyReLU(0.1, inplace=True),
        )

        self.blocks = nn.ModuleList([
            _PropResBlock(hidden_dim, kernel_size, f"cprop_blk{i}")
            for i in range(num_blocks)
        ])

        self.output_proj = spconv.SparseSequential(
            spconv.SubMConv3d(
                hidden_dim, color_dim + 1,
                kernel_size=1, bias=True,
                indice_key="cprop_out",
            ),
        )

    @staticmethod
    def _safe_logit(x: torch.Tensor, eps: float = 0.01) -> torch.Tensor:
        x = x.clamp(eps, 1.0 - eps)
        return torch.log(x / (1.0 - x))

    def _aggregate_voxel_rgb(
        self,
        sampled_rgb: torch.Tensor,
        vis_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """将 per-query RGB 聚合为 per-voxel RGB。

        Args:
            sampled_rgb: [N, K, 3]
            vis_mask:    [N, K, 1]

        Returns:
            voxel_rgb:   [N, 3]   可见 query 的 RGB 均值
            voxel_vis:   [N, 1]   体素级可见性 (>=1 个 query 可见 → 1)
        """
        vis_count = vis_mask.sum(dim=1)                        # [N, 1]
        rgb_masked = sampled_rgb * vis_mask                    # [N, K, 3]
        rgb_sum = rgb_masked.sum(dim=1)                        # [N, 3]
        voxel_rgb = rgb_sum / vis_count.clamp(min=1)           # [N, 3]
        voxel_vis = (vis_count > 0).float()                    # [N, 1]
        return voxel_rgb, voxel_vis

    @staticmethod
    def _pack_coords(
        coords_bxyz: torch.Tensor,
        spatial_shape_xyz: list[int],
    ) -> torch.Tensor:
        sx, sy, sz = spatial_shape_xyz
        b = coords_bxyz[:, 0].long()
        x = coords_bxyz[:, 1].long()
        y = coords_bxyz[:, 2].long()
        z = coords_bxyz[:, 3].long()
        return ((b * sx + x) * sy + y) * sz + z

    def _compute_voxel_support_mask(
        self,
        coords: torch.Tensor,
        batch_idxs: torch.Tensor,
        voxel_vis: torch.Tensor,
        chebyshev_radius: int = 2,
    ) -> torch.Tensor:
        """Mark voxels that lie inside the visible-seed propagation support."""
        N = coords.shape[0]
        if N == 0:
            return voxel_vis.new_zeros((0, 1))

        coords_i = coords.int()
        batch_i = batch_idxs.int()
        spatial_shape_xyz = [
            int(coords_i[:, 0].max().item()) + 1,
            int(coords_i[:, 1].max().item()) + 1,
            int(coords_i[:, 2].max().item()) + 1,
        ]
        coords_bxyz = torch.cat([batch_i.unsqueeze(1), coords_i], dim=1)
        visible = voxel_vis.squeeze(-1) > 0.5
        if not visible.any():
            return voxel_vis.new_zeros((N, 1))

        visible_coords = coords_bxyz[visible]
        offset_range = torch.arange(
            -chebyshev_radius,
            chebyshev_radius + 1,
            device=coords.device,
            dtype=torch.int32,
        )
        offsets = torch.stack(
            torch.meshgrid(offset_range, offset_range, offset_range, indexing="ij"),
            dim=-1,
        ).reshape(-1, 3)

        expanded_xyz = visible_coords[:, None, 1:] + offsets[None, :, :]
        expanded_batch = visible_coords[:, None, 0:1].expand(-1, offsets.shape[0], -1)
        expanded_bxyz = torch.cat([expanded_batch, expanded_xyz], dim=-1).reshape(-1, 4)
        valid = (
            (expanded_bxyz[:, 1] >= 0) & (expanded_bxyz[:, 1] < spatial_shape_xyz[0]) &
            (expanded_bxyz[:, 2] >= 0) & (expanded_bxyz[:, 2] < spatial_shape_xyz[1]) &
            (expanded_bxyz[:, 3] >= 0) & (expanded_bxyz[:, 3] < spatial_shape_xyz[2])
        )
        expanded_bxyz = expanded_bxyz[valid]

        support_keys = torch.unique(self._pack_coords(expanded_bxyz, spatial_shape_xyz))
        support_keys, _ = torch.sort(support_keys)
        query_keys = self._pack_coords(coords_bxyz, spatial_shape_xyz)
        pos = torch.searchsorted(support_keys, query_keys)
        valid_pos = pos < support_keys.shape[0]
        has_support = torch.zeros(N, device=coords.device, dtype=torch.bool)
        if valid_pos.any():
            matched = support_keys[
                pos[valid_pos].clamp(max=support_keys.shape[0] - 1)
            ] == query_keys[valid_pos]
            has_support[valid_pos] = matched
        return has_support.unsqueeze(-1).to(dtype=voxel_vis.dtype)

    def forward(
        self,
        sampled_rgb: torch.Tensor,
        vis_mask: torch.Tensor,
        coords: torch.Tensor,
        batch_idxs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """传播 RGB 特征。

        Args:
            sampled_rgb: [N, K, 3]  投影采样的 RGB
            vis_mask:    [N, K, 1]  可见性掩码
            coords:      [N, 3]     体素坐标 (X, Y, Z)
            batch_idxs:  [N]        帧索引

        Returns:
            propagated_rgb: [N, K, 3]  有界传播后的 RGB prior
        """
        N, K, _ = sampled_rgb.shape
        device = sampled_rgb.device

        voxel_rgb, voxel_vis = self._aggregate_voxel_rgb(sampled_rgb, vis_mask)

        feat_in = torch.cat([voxel_rgb, voxel_vis], dim=-1)   # [N, 4]

        if coords.dtype not in (torch.int32, torch.int64):
            coords = coords.int()
        if batch_idxs.dtype not in (torch.int32, torch.int64):
            batch_idxs = batch_idxs.int()

        idx_zyxb = torch.stack(
            [batch_idxs.int(),
             coords[:, 2].int(),
             coords[:, 1].int(),
             coords[:, 0].int()],
            dim=1,
        ).contiguous()

        batch_size = int(batch_idxs.max().item()) + 1
        spatial_shape = [
            int(coords[:, 2].max().item()) + 1,
            int(coords[:, 1].max().item()) + 1,
            int(coords[:, 0].max().item()) + 1,
        ]

        with torch.amp.autocast("cuda", enabled=False):
            sp = spconv.SparseConvTensor(
                features=feat_in.float(),
                indices=idx_zyxb,
                spatial_shape=spatial_shape,
                batch_size=batch_size,
            )

            sp = self.input_proj(sp)

            for block in self.blocks:
                sp = block(sp)

            sp = self.output_proj(sp)

        vis_mask_bool = vis_mask > 0.5
        prop_feat = self._extract_at_indices(sp, idx_zyxb, spatial_shape, N, device)
        delta_logit = prop_feat[:, :self.color_dim]
        support_logit = prop_feat[:, self.color_dim:self.color_dim + 1]

        voxel_support = self._compute_voxel_support_mask(
            coords=coords,
            batch_idxs=batch_idxs,
            voxel_vis=voxel_vis,
            chebyshev_radius=2,
        )
        propagated_support_mask = voxel_support.unsqueeze(1) * (~vis_mask_bool).to(dtype=voxel_vis.dtype)

        base_rgb = voxel_rgb.unsqueeze(1).expand_as(sampled_rgb)
        base_logit = self._safe_logit(base_rgb)
        delta = self.delta_max * torch.tanh(delta_logit).unsqueeze(1)
        invisible_rgb = torch.sigmoid(base_logit + delta)
        result = torch.where(vis_mask_bool, sampled_rgb, invisible_rgb)

        invisible_prior_conf = (
            self.support_floor
            + self.support_scale
            * torch.sigmoid(support_logit).unsqueeze(1)
            * propagated_support_mask
        ).clamp(0.0, 1.0)
        prior_confidence_mask = torch.where(vis_mask_bool, torch.ones_like(vis_mask), invisible_prior_conf)

        return result, prior_confidence_mask, propagated_support_mask

    @staticmethod
    def _extract_at_indices(
        sp: "spconv.SparseConvTensor",
        query_indices: torch.Tensor,
        spatial_shape: list,
        N: int,
        device: torch.device,
    ) -> torch.Tensor:
        """从 spconv SparseConvTensor 中按坐标提取特征。

        与 SparseEncoderSpconv._features_at_spconv_indices 逻辑一致。
        """
        C = sp.features.shape[1]
        out = torch.zeros(N, C, device=device, dtype=sp.features.dtype)
        if N == 0:
            return out

        src_idx = sp.indices.int()
        sz, sy, sx = spatial_shape

        def _pack(idx: torch.Tensor) -> torch.Tensor:
            b = idx[:, 0].long()
            z = idx[:, 1].long()
            y = idx[:, 2].long()
            x = idx[:, 3].long()
            return ((b * sz + z) * sy + y) * sx + x

        key_src = _pack(src_idx)
        key_q = _pack(query_indices.int().to(device))

        key_src_sorted, order = torch.sort(key_src)
        feat_sorted = sp.features[order]
        pos = torch.searchsorted(key_src_sorted, key_q)
        valid = (pos < key_src_sorted.shape[0]) & (
            key_src_sorted[pos.clamp(max=key_src_sorted.shape[0] - 1)] == key_q
        )
        if valid.any():
            out[valid] = feat_sorted[pos[valid]]
        return out
