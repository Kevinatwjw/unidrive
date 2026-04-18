"""稀疏编码器。

[Backbone] 3D Sparse CNN — spconv 2.x 后端
U-Net 级联架构 + Sparse Factorized Bottleneck（替代 Dense MSCA Bottleneck）。

显存优化策略：
1. SparseBNeck：完全稀疏的 bottleneck，无 Sparse→Dense 转换
   - 原 DenseNetSpconv 在 s8 处生成 [B, 1024, 25, 25, 2] dense tensor，
     backward 保存 12+ 中间激活，峰值显存极高
   - SparseBNeck 全程在 sparse 索引上操作，激活内存 O(N_active·C)
2. AMP 范围收窄：仅 grid_sample 处保持 FP32，其余 sparse conv 使用 AMP dtype
   - 原 autocast(enabled=False) 包裹整个 encoder，全程 FP32 导致激活内存翻倍

Open-source reuse references:
- COTR (occupancy transformer baseline components):
  https://github.com/NotACracker/COTR
- MMDetection3D (sparse conv engineering conventions):
  https://github.com/open-mmlab/mmdetection3d
- SparseOcc (spatially-decomposed sparse conv design):
  https://github.com/MCG-NJU/SparseOcc
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

import spconv.pytorch as spconv

from .blocks import SparseBNeck


# ============================================================================
# 坐标系约定（关键！避免 X/Y 轴陷阱）
# ============================================================================
#
# 1. OCC 存储格式 (generate_occ.py / labels.npz):
#    - sem_grid shape: [X, Y, Z] = [200, 200, 16]
#    - X = 车头前方 (ego X-axis), Y = 车辆左侧, Z = 高度
#
# 2. Dataset (np.nonzero 输出):
#    - coords[:, 0] = X, coords[:, 1] = Y, coords[:, 2] = Z
#
# 3. BEV 特征图: [B, C, H=X, W=Y]，grid_sample x 对应 W=Y，y 对应 H=X
#
# 4. spconv 坐标格式: [batch_idx, Z, Y, X]
#
# ============================================================================

BEV_GRID_HW = (200, 200)  # (H, W) = (X, Y) 与体素 BEV 分辨率一致


def _bev_grid_from_coords(
    coords: torch.Tensor,
    h: int = BEV_GRID_HW[0],
    w: int = BEV_GRID_HW[1],
) -> torch.Tensor:
    """从体素坐标构建 grid_sample 所需的归一化网格。

    Args:
        coords: [N, 3]，coords[:, 0]=X, coords[:, 1]=Y, coords[:, 2]=Z。
        h, w: BEV 高宽 (H=X, W=Y)。

    Returns:
        grid: [N, 1, 1, 2]，最后一维为 (norm_x, norm_y)。
              对于 grid_sample：x 对应 W 维度，y 对应 H 维度。
              因此 (norm_x, norm_y) = (Y_norm, X_norm)。
    """
    x_idx = coords[:, 0].float()  # X (对应 BEV 的 H 维度)
    y_idx = coords[:, 1].float()  # Y (对应 BEV 的 W 维度)

    # grid_sample 的 grid 格式: (x, y) 其中 x 索引 W 维度，y 索引 H 维度
    # BEV shape 是 [B, C, H=X, W=Y]
    # 所以 grid 的 x 对应 W=Y，grid 的 y 对应 H=X
    norm_grid_x = (y_idx / (w - 1)) * 2.0 - 1.0  # Y -> grid_x (索引 W)
    norm_grid_y = (x_idx / (h - 1)) * 2.0 - 1.0  # X -> grid_y (索引 H)

    grid = torch.stack([norm_grid_x, norm_grid_y], dim=-1).unsqueeze(1).unsqueeze(1)  # [N, 1, 1, 2]
    return grid


# ============================================================================
# spconv 2.x 工具函数
# ============================================================================

def _pack_spconv_indices(indices_zyxb: torch.Tensor, spatial_shape_zyx: Tuple[int, int, int]) -> torch.Tensor:
    """Pack [N,4]=[b,z,y,x] indices into int64 keys."""
    b = indices_zyxb[:, 0].long()
    z = indices_zyxb[:, 1].long()
    y = indices_zyxb[:, 2].long()
    x = indices_zyxb[:, 3].long()
    sz, sy, sx = int(spatial_shape_zyx[0]), int(spatial_shape_zyx[1]), int(spatial_shape_zyx[2])
    return (((b * sz + z) * sy + y) * sx + x)


@torch.no_grad()
def _features_at_spconv_indices(
    sp_tensor: "spconv.SparseConvTensor",
    query_indices_zyxb: torch.Tensor,
) -> torch.Tensor:
    """Extract features at query indices for spconv sparse tensor."""
    src_idx = sp_tensor.indices.int()
    src_feat = sp_tensor.features
    C = src_feat.shape[1]
    out = torch.zeros(query_indices_zyxb.shape[0], C, device=src_feat.device, dtype=src_feat.dtype)
    if query_indices_zyxb.numel() == 0 or src_idx.numel() == 0:
        return out

    spatial_shape = tuple(int(v) for v in sp_tensor.spatial_shape)
    key_src = _pack_spconv_indices(src_idx, spatial_shape)
    key_q = _pack_spconv_indices(query_indices_zyxb.int().to(src_feat.device), spatial_shape)

    key_src_sorted, order = torch.sort(key_src)
    feat_sorted = src_feat[order]
    pos = torch.searchsorted(key_src_sorted, key_q)
    valid = (pos < key_src_sorted.shape[0]) & (key_src_sorted[pos.clamp(max=key_src_sorted.shape[0] - 1)] == key_q)
    if valid.any():
        out[valid] = feat_sorted[pos[valid]]
    return out


class SparseEncoderSpconv(nn.Module):
    """Sparse 3D U-Net encoder using spconv 2.x.

    - Encoder: s1 -> s2 -> s4 -> s8
    - Bottleneck: SparseBNeck（全稀疏，多尺度分解卷积，替代 DenseNetSpconv）
    - Decoder: inverse conv + skip fusion

    显存优化：
    1. SparseBNeck 无 dense 转换，backward 激活内存从 O(B·C·X·Y·Z) → O(N·C)
    2. grid_sample FP32 独立作用域，其余 sparse conv 跟随外部 AMP dtype
    """

    def __init__(
        self,
        in_channels: int = 128,
        base_channels: int = 128,
        num_layers: int = 2,
        use_unet: bool = True,
        in_channels_list: Optional[list] = None,
        num_blocks_list: Optional[list] = None,
        voxel_size: Optional[list] = None,
        num_bottleneck_blocks: int = 3,
        bottleneck_mid_c: Optional[int] = None,
        kernel_size: int = 3,
        bev_channels: int = 32,
        use_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        if spconv is None:
            raise ImportError("spconv is not installed. Install spconv-cu12x package first.")

        self.in_channels = in_channels
        self.base_channels = base_channels
        self.use_unet = use_unet
        self.bev_channels = bev_channels
        self.use_checkpoint = use_checkpoint
        self.voxel_size = voxel_size if voxel_size is not None else [200, 200, 16]

        if in_channels_list is None:
            in_channels_list = [base_channels, base_channels * 2, base_channels * 4, base_channels * 8]
        if num_blocks_list is None:
            num_blocks_list = [2, 2, 2, 2]
        self.in_channels_list = in_channels_list

        fusion_in = in_channels + bev_channels
        self.input_proj_with_bev = spconv.SparseSequential(
            spconv.SubMConv3d(fusion_in, in_channels_list[0], kernel_size=1, bias=False, indice_key="sp_input_with_bev"),
            nn.BatchNorm1d(in_channels_list[0]),
            nn.LeakyReLU(0.1, inplace=True),
        )
        self.input_proj_no_bev = spconv.SparseSequential(
            spconv.SubMConv3d(in_channels, in_channels_list[0], kernel_size=1, bias=False, indice_key="sp_input_no_bev"),
            nn.BatchNorm1d(in_channels_list[0]),
            nn.LeakyReLU(0.1, inplace=True),
        )

        def _replace_feature(x: "spconv.SparseConvTensor", feat: torch.Tensor) -> "spconv.SparseConvTensor":
            return x.replace_feature(feat)

        class _SpconvResBlock(nn.Module):
            def __init__(self, c: int, k: int, indice_key: str):
                super().__init__()
                p = k // 2
                self.conv1 = spconv.SubMConv3d(c, c, kernel_size=k, padding=p, bias=False, indice_key=indice_key)
                self.bn1 = nn.BatchNorm1d(c)
                self.relu = nn.LeakyReLU(0.1, inplace=True)
                self.conv2 = spconv.SubMConv3d(c, c, kernel_size=k, padding=p, bias=False, indice_key=indice_key)
                self.bn2 = nn.BatchNorm1d(c)

            def forward(self, x: "spconv.SparseConvTensor") -> "spconv.SparseConvTensor":
                identity = x
                out = self.conv1(x)
                out = _replace_feature(out, self.bn1(out.features))
                out = _replace_feature(out, self.relu(out.features))
                out = self.conv2(out)
                out = _replace_feature(out, self.bn2(out.features))
                out = _replace_feature(out, out.features + identity.features)
                out = _replace_feature(out, self.relu(out.features))
                return out

        def _make_stage(c: int, n: int, prefix: str) -> nn.Module:
            return nn.Sequential(*[_SpconvResBlock(c, kernel_size, f"{prefix}_{i}") for i in range(n)])

        def _down(cin: int, cout: int, indice_key: str) -> nn.Module:
            return spconv.SparseSequential(
                spconv.SparseConv3d(cin, cout, kernel_size=2, stride=2, bias=False, indice_key=indice_key),
                nn.BatchNorm1d(cout),
                nn.LeakyReLU(0.1, inplace=True),
            )

        def _up(cin: int, cout: int, indice_key: str) -> nn.Module:
            return spconv.SparseSequential(
                spconv.SparseInverseConv3d(cin, cout, kernel_size=2, indice_key=indice_key, bias=False),
                nn.BatchNorm1d(cout),
                nn.LeakyReLU(0.1, inplace=True),
            )

        if use_unet:
            # encoder
            self.s1 = _make_stage(in_channels_list[0], num_blocks_list[0], "sp_s1")
            self.s1s2 = _down(in_channels_list[0], in_channels_list[1], "sp_down2")
            self.s2 = _make_stage(in_channels_list[1], num_blocks_list[1], "sp_s2")
            self.s2s4 = _down(in_channels_list[1], in_channels_list[2], "sp_down4")
            self.s4 = _make_stage(in_channels_list[2], num_blocks_list[2], "sp_s4")
            self.s4s8 = _down(in_channels_list[2], in_channels_list[3], "sp_down8")
            self.s8 = _make_stage(in_channels_list[3], num_blocks_list[3], "sp_s8")

            self.sparse_bottleneck = SparseBNeck(
                c=in_channels_list[3],
                num_blocks=num_bottleneck_blocks,
                mid_c=bottleneck_mid_c,
            )

            # decoder
            self.up3 = _up(in_channels_list[3], in_channels_list[2], "sp_down8")
            self.fuse3 = spconv.SparseSequential(
                spconv.SubMConv3d(in_channels_list[2] * 2, in_channels_list[2], kernel_size=1, bias=False, indice_key="sp_fuse3"),
                nn.BatchNorm1d(in_channels_list[2]),
                nn.LeakyReLU(0.1, inplace=True),
            )
            self.up2 = _up(in_channels_list[2], in_channels_list[1], "sp_down4")
            self.fuse2 = spconv.SparseSequential(
                spconv.SubMConv3d(in_channels_list[1] * 2, in_channels_list[1], kernel_size=1, bias=False, indice_key="sp_fuse2"),
                nn.BatchNorm1d(in_channels_list[1]),
                nn.LeakyReLU(0.1, inplace=True),
            )
            self.up1 = _up(in_channels_list[1], in_channels_list[0], "sp_down2")
            self.fuse1 = spconv.SparseSequential(
                spconv.SubMConv3d(in_channels_list[0] * 2, in_channels_list[0], kernel_size=1, bias=False, indice_key="sp_fuse1"),
                nn.BatchNorm1d(in_channels_list[0]),
                nn.LeakyReLU(0.1, inplace=True),
            )

            if in_channels_list[0] != base_channels:
                self.output_proj = spconv.SparseSequential(
                    spconv.SubMConv3d(in_channels_list[0], base_channels, kernel_size=1, bias=False, indice_key="sp_out"),
                    nn.BatchNorm1d(base_channels),
                    nn.LeakyReLU(0.1, inplace=True),
                )
            else:
                self.output_proj = nn.Identity()
        else:
            blocks = []
            for i in range(num_layers):
                blocks.extend(
                    [
                        spconv.SubMConv3d(base_channels, base_channels, kernel_size=3, padding=1, bias=False, indice_key=f"sp_flat_{i}"),
                        nn.BatchNorm1d(base_channels),
                        nn.LeakyReLU(0.1, inplace=True),
                    ]
                )
            self.flat_net = spconv.SparseSequential(*blocks)

    def forward(
        self,
        features: torch.Tensor,
        coords: torch.Tensor,
        batch_idxs: Optional[torch.Tensor] = None,
        bev_feats: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if batch_idxs is None:
            raise ValueError("batch_idxs is required for SparseEncoderSpconv.")
        if coords.dim() != 2 or coords.shape[1] != 3:
            raise ValueError(f"coords must be [N,3], got {tuple(coords.shape)}")
        if coords.dtype not in (torch.int32, torch.int64):
            coords = coords.int()
        if batch_idxs.dtype not in (torch.int32, torch.int64):
            batch_idxs = batch_idxs.int()
        if int(coords.min().item()) < 0:
            raise ValueError("coords contains negative values, invalid for sparse encoding.")

        device = features.device

        # ---- BEV grid_sample: 仅此处需要 FP32（bilinear 精度敏感）----
        if bev_feats is not None:
            with torch.amp.autocast("cuda", enabled=False):
                h, w = BEV_GRID_HW
                grid = _bev_grid_from_coords(coords, h=h, w=w).to(device)
                sampled = []
                for b in batch_idxs.flatten().unique(sorted=True):
                    b_val = int(b.item())
                    mask_b = batch_idxs.flatten() == b
                    grid_b = grid[mask_b].reshape(1, -1, 1, 2)
                    out_b = F.grid_sample(
                        bev_feats[b_val:b_val + 1].float(),
                        grid_b.float(),
                        mode="bilinear",
                        padding_mode="zeros",
                        align_corners=True,
                    )
                    sampled.append(out_b.squeeze(0).squeeze(-1).T)
                bev_sampled = torch.cat(sampled, dim=0).to(features.dtype)
            features = torch.cat([features, bev_sampled], dim=-1)

        # ---- 构建 spconv SparseConvTensor（以 AMP dtype 运行）----
        idx_zyxb = torch.stack(
            [batch_idxs.int(), coords[:, 2].int(), coords[:, 1].int(), coords[:, 0].int()],
            dim=1,
        ).contiguous()
        batch_size = int(batch_idxs.max().item()) + 1
        spatial_shape = [
            int(coords[:, 2].max().item()) + 1,
            int(coords[:, 1].max().item()) + 1,
            int(coords[:, 0].max().item()) + 1,
        ]
        x = spconv.SparseConvTensor(
            features=features,
            indices=idx_zyxb,
            spatial_shape=spatial_shape,
            batch_size=batch_size,
        )
        if bev_feats is not None:
            x = self.input_proj_with_bev(x)
        else:
            x = self.input_proj_no_bev(x)

        if self.use_unet:
            s1 = self.s1(x)
            s2 = self.s2(self.s1s2(s1))
            s4 = self.s4(self.s2s4(s2))
            s8 = self.s8(self.s4s8(s4))

            # 全稀疏 bottleneck（无 dense 转换）
            s8 = self.sparse_bottleneck(s8)

            u4 = self.up3(s8)
            u4 = u4.replace_feature(torch.cat([u4.features, s4.features], dim=1))
            u4 = self.fuse3(u4)

            u2 = self.up2(u4)
            u2 = u2.replace_feature(torch.cat([u2.features, s2.features], dim=1))
            u2 = self.fuse2(u2)

            u1 = self.up1(u2)
            u1 = u1.replace_feature(torch.cat([u1.features, s1.features], dim=1))
            u1 = self.fuse1(u1)

            x_out = self.output_proj(u1) if not isinstance(self.output_proj, nn.Identity) else u1
        else:
            x_out = self.flat_net(x)

        return _features_at_spconv_indices(x_out, idx_zyxb)
