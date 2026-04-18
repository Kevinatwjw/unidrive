"""稀疏编码器。

[Backbone] 3D Sparse CNN — 双后端支持 (TorchSparse / spconv)
U-Net 级联架构 + Dense Attention Bottleneck（参考 SUGOcc）。

双后端:
- TorchSparse v2.x: SparseEncoder
  坐标格式 [x, y, z, batch_idx]
- spconv 2.x: SparseEncoderSpconv
  坐标格式 [batch_idx, z, y, x]

两者功能完全一致，通过 geo_refiner.py 中 sparse_backend 配置切换。

Open-source reuse references:
- COTR (occupancy transformer baseline components):
  https://github.com/NotACracker/COTR
- MMDetection3D (sparse conv engineering conventions):
  https://github.com/open-mmlab/mmdetection3d
"""

from typing import Optional, Tuple
import logging
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as cp

try:
    import torchsparse
    import torchsparse.nn as spnn
    from torchsparse import SparseTensor
    from torchsparse.nn import functional as spf
except ImportError:
    torchsparse = None
    spnn = None
    SparseTensor = None
    spf = None

import spconv.pytorch as spconv

from mmengine.model import BaseModule
from .blocks import MSCABlock

if torchsparse is not None:
    from .blocks import SparseResBlock, BasicConvolutionBlock
else:
    SparseResBlock = None
    BasicConvolutionBlock = None


# ============================================================================
# 坐标系约定（关键！避免 X/Y 轴陷阱）
# ============================================================================
# 
# 1. OCC 存储格式 (generate_occ.py / labels.npz):
#    - sem_grid shape: [X, Y, Z] = [200, 200, 16]
#    - X = 车头前方 (ego X-axis)
#    - Y = 车辆左侧 (ego Y-axis)
#    - Z = 高度
#
# 2. Dataset (np.nonzero 输出):
#    - coords[:, 0] = dim0 = X
#    - coords[:, 1] = dim1 = Y
#    - coords[:, 2] = dim2 = Z
#
# 3. BEV 特征图 (经过 flip + rot90 变换后):
#    - bev_feats shape: [B, C, H, W] 其中 H=X, W=Y（与 OCC 对齐）
#    - grid_sample 要求 grid 为 (x, y)，其中 x 对应 W=Y，y 对应 H=X
#
# 4. TorchSparse 坐标格式:
#    - [X, Y, Z, batch_idx]
#
# 5. Dense Bottleneck (MSCABlock):
#    - 输入 shape: [B, C, X, Y, Z]
#    - (7, 1, 1) 卷积作用于 X 轴（车头方向）
#    - (1, 7, 1) 卷积作用于 Y 轴（车辆左右）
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


def sparse_to_dense(x: SparseTensor, shape: list) -> torch.Tensor:
    """将 TorchSparse SparseTensor 转换为 Dense Tensor。

    Args:
        x: TorchSparse SparseTensor，坐标格式 [x, y, z, batch]。
        shape: 输出形状 [B, C, X, Y, Z]。

    Returns:
        Dense tensor [B, C, X, Y, Z]。
    """
    B, C, X, Y, Z = shape
    device = x.feats.device
    dense = torch.zeros(B, C, X, Y, Z, device=device, dtype=x.feats.dtype)

    coords = x.coords  # [N, 4] = [x, y, z, batch]
    feats = x.feats    # [N, C]

    # 提取坐标
    cx = coords[:, 0].long()
    cy = coords[:, 1].long()
    cz = coords[:, 2].long()
    cb = coords[:, 3].long()

    # 边界检查
    valid = (cx >= 0) & (cx < X) & (cy >= 0) & (cy < Y) & (cz >= 0) & (cz < Z) & (cb >= 0) & (cb < B)
    cx, cy, cz, cb = cx[valid], cy[valid], cz[valid], cb[valid]
    feats_valid = feats[valid]

    # 填充 dense tensor
    dense[cb, :, cx, cy, cz] = feats_valid

    return dense


def dense_to_sparse(dense: torch.Tensor, stride: int = 1) -> SparseTensor:
    """将 Dense Tensor 转换为 TorchSparse SparseTensor。

    Args:
        dense: Dense tensor [B, C, X, Y, Z]。
        stride: 输出 SparseTensor 的 stride。

    Returns:
        TorchSparse SparseTensor。
    """
    B, C, X, Y, Z = dense.shape
    device = dense.device

    # 找到所有非零位置
    # 这里假设所有位置都有效（Dense Bottleneck 后）
    # 更高效的方式是只保留原始稀疏位置，但这需要传入原始坐标
    coords_list = []
    feats_list = []

    for b in range(B):
        # 获取该 batch 的非零位置
        # 注意：对于 Dense Attention，我们假设所有位置都有特征
        # 这里使用 nonzero 会过滤掉全零特征，需要根据实际情况调整
        feat_b = dense[b].permute(1, 2, 3, 0).reshape(-1, C)  # [X*Y*Z, C]

        # 生成所有坐标
        x_coords = torch.arange(X, device=device)
        y_coords = torch.arange(Y, device=device)
        z_coords = torch.arange(Z, device=device)
        xx, yy, zz = torch.meshgrid(x_coords, y_coords, z_coords, indexing='ij')
        coords_b = torch.stack([xx.flatten(), yy.flatten(), zz.flatten()], dim=1)  # [X*Y*Z, 3]
        batch_col = torch.full((coords_b.shape[0], 1), b, device=device, dtype=torch.int32)
        coords_b = torch.cat([coords_b, batch_col], dim=1)  # [X*Y*Z, 4]

        coords_list.append(coords_b)
        feats_list.append(feat_b)

    coords_all = torch.cat(coords_list, dim=0).int()  # [N, 4]
    feats_all = torch.cat(feats_list, dim=0)          # [N, C]

    return SparseTensor(feats=feats_all, coords=coords_all, stride=stride)


@torch.no_grad()
def features_at_coordinates(x: SparseTensor, query_coords: torch.Tensor) -> torch.Tensor:
    """在给定坐标处提取特征（严格 GPU 路径）。

    使用 TorchSparse v2.x 的 sphash + sphashquery 完成坐标匹配。
    在 GPU 路径下不吞错；异常直接抛出，避免静默退化到 CPU。

    Args:
        x: TorchSparse SparseTensor (Source)。
        query_coords: 查询坐标 [M, 4] = [x, y, z, batch]（整数）。

    Returns:
        特征 [M, C]，未找到的坐标返回零向量。
    """
    # 1. 基础检查
    if query_coords.shape[0] == 0:
        return torch.zeros(0, x.feats.shape[1], device=x.feats.device, dtype=x.feats.dtype)

    # 2. 设备判断
    is_cuda = x.feats.is_cuda

    # -------------------------------------------------------------------------
    # 分支 A: GPU 高速通道 (TorchSparse Kernel)
    # -------------------------------------------------------------------------
    if is_cuda:
        # 确保 query 也在 GPU
        source_coords = x.coords.int()
        query_coords_gpu = query_coords.to(x.feats.device).int()

        # TorchSparse v2.x: 先 hash，再用 sphashquery 查询索引。
        query_hash = spf.sphash(query_coords_gpu)
        source_hash = spf.sphash(source_coords)
        indices = spf.sphashquery(query_hash, source_hash)

        # 提取特征
        M = query_coords_gpu.shape[0]
        C = x.feats.shape[1]
        output = torch.zeros(M, C, device=x.feats.device, dtype=x.feats.dtype)

        # 掩码：找到有效索引 (indices != -1)
        mask = (indices != -1)
        valid_indices = indices[mask].long()

        if valid_indices.numel() > 0:
            output[mask] = x.feats[valid_indices]

        return output

    # -------------------------------------------------------------------------
    # 分支 B: CPU 兜底通道 (Python Loop)
    # -------------------------------------------------------------------------
    else:
        return _features_at_coordinates_cpu(x, query_coords)


def _features_at_coordinates_cpu(x: SparseTensor, query_coords: torch.Tensor) -> torch.Tensor:
    """CPU 慢速实现（仅用于 Debug 或无 GPU 环境）。

    Args:
        x: TorchSparse SparseTensor (Source)。
        query_coords: 查询坐标 [M, 4] = [x, y, z, batch]（整数）。

    Returns:
        特征 [M, C]，未找到的坐标返回零向量。
    """
    device = x.feats.device
    C = x.feats.shape[1]
    N_query = query_coords.shape[0]

    if N_query == 0:
        return torch.zeros(0, C, device=device, dtype=x.feats.dtype)

    coords = x.coords.long()
    query_coords_long = query_coords.long().to(device)

    # 计算安全的编码基数
    if coords.shape[0] == 0:
        raise ValueError(
            "Source SparseTensor has no coordinates. "
            "Cannot perform features_at_coordinates on empty tensor."
        )

    max_x = max(coords[:, 0].max().item(), query_coords_long[:, 0].max().item()) + 1
    max_y = max(coords[:, 1].max().item(), query_coords_long[:, 1].max().item()) + 1
    max_z = max(coords[:, 2].max().item(), query_coords_long[:, 2].max().item()) + 1

    def encode(c: torch.Tensor) -> torch.Tensor:
        return c[:, 0] + c[:, 1] * max_x + c[:, 2] * max_x * max_y + c[:, 3] * max_x * max_y * max_z

    keys = encode(coords)
    query_keys = encode(query_coords_long)

    # 创建查找表（使用字典实现高效查找）
    # 注意：这在 N 很大时会慢，但作为 fallback 足够了
    key_to_idx = {k.item(): i for i, k in enumerate(keys)}

    output = torch.zeros(N_query, C, device=device, dtype=x.feats.dtype)

    # 批量匹配坐标
    for i, qk in enumerate(query_keys):
        idx = key_to_idx.get(qk.item())
        if idx is not None:
            output[i] = x.feats[idx]

    return output


class DenseNet(BaseModule):
    """DenseNet Bottleneck（用于 U-Net 最低分辨率层）。

    在最低分辨率处进行全局上下文聚合，使用 MSCA 注意力模块。
    """

    def __init__(
        self,
        in_channels: int = 128,
        num_blocks: int = 3,
        out_channels: Optional[int] = None,
    ) -> None:
        """初始化 DenseNet。

        Args:
            in_channels: 输入通道数。
            num_blocks: MSCA Block 数量。
            out_channels: 输出通道数（默认等于 in_channels）。
        """
        super().__init__()
        if out_channels is None:
            out_channels = in_channels

        self.layers = nn.ModuleList()
        for _ in range(num_blocks):
            self.layers.append(MSCABlock(dim=in_channels))

    def forward(self, x: SparseTensor, voxel_shape: list = [16, 16, 2]) -> SparseTensor:
        """前向传播。

        Args:
            x: 输入稀疏张量。
            voxel_shape: 体素形状 [X, Y, Z]（用于 dense 转换）。

        Returns:
            输出稀疏张量。
        """
        stride = x.stride
        device = x.feats.device

        # 获取 batch size
        B = (x.coords[:, 3].max() + 1).int().item()
        C = x.feats.shape[1]

        # Sparse -> Dense
        dense_shape = [B, C, voxel_shape[0], voxel_shape[1], voxel_shape[2]]
        x_dense = sparse_to_dense(x, dense_shape)

        # Dense Attention Blocks
        for layer in self.layers:
            x_dense = layer(x_dense)

        # Dense -> Sparse (保留原始稀疏结构)
        # 从原始坐标提取特征
        coords = x.coords  # [N, 4]
        cx = coords[:, 0].long()
        cy = coords[:, 1].long()
        cz = coords[:, 2].long()
        cb = coords[:, 3].long()

        # 边界检查并提取特征
        valid = (cx >= 0) & (cx < voxel_shape[0]) & (cy >= 0) & (cy < voxel_shape[1]) & (cz >= 0) & (cz < voxel_shape[2])
        new_feats = torch.zeros(coords.shape[0], C, device=device, dtype=x_dense.dtype)
        new_feats[valid] = x_dense[cb[valid], :, cx[valid], cy[valid], cz[valid]]

        return SparseTensor(feats=new_feats, coords=coords, stride=stride)


class SparseEncoder(BaseModule):
    """稀疏 3D CNN 编码器（升级版：U-Net 架构）- TorchSparse 版本。

    基于 TorchSparse 的级联稀疏 U-Net，参考 SUGOcc 实现。
    包含：
    - Encoder 路径：4 级下采样金字塔（s1, s1s2, s2s4, s4s8）
    - Bottleneck：DenseNet with MSCA Attention（全局上下文聚合）
    - Decoder 路径：上采样 + Skip Connection（恢复分辨率）

    注意：为了保持接口兼容性，最终输出与输入坐标对齐的特征。
    """

    def __init__(
        self,
        in_channels: int = 128,
        base_channels: int = 128,
        num_layers: int = 2,
        # U-Net 特定参数
        use_unet: bool = True,
        in_channels_list: Optional[list] = None,
        num_blocks_list: Optional[list] = None,
        voxel_size: Optional[list] = None,
        num_dense_blocks: int = 3,
        kernel_size: int = 3,
        cross_kernel: bool = True,  # 已弃用，保留接口兼容
        bev_channels: int = 32,
        use_checkpoint: bool = False,
    ) -> None:
        """初始化稀疏编码器。

        Args:
            in_channels: 输入通道数（通常是语义嵌入维度）。
            base_channels: 基础通道数。
            num_layers: 残差块层数（如果 use_unet=False）。
            use_unet: 是否使用 U-Net 架构（默认 True）。
            in_channels_list: U-Net 各层通道数列表 [s1, s2, s3, s4]。
            num_blocks_list: U-Net 各层残差块数量列表 [n1, n2, n3, n4]。
            voxel_size: 体素大小 [X, Y, Z]（用于 Bottleneck）。
            num_dense_blocks: Bottleneck 中 MSCA Block 数量。
            kernel_size: 卷积核大小。
            cross_kernel: 已弃用（TorchSparse 不支持 Hyper Cross）。
            bev_channels: BEV 特征通道数（用于 Deep Fusion，默认 32）。
            use_checkpoint: 在 Dense Bottleneck 上启用 gradient checkpointing。
        """
        super().__init__()
        if torchsparse is None:
            raise ImportError(
                "SparseEncoder requires torchsparse. "
                "Either install torchsparse or use sparse_backend='spconv' to use SparseEncoderSpconv."
            )
        self._logger = logging.getLogger(__name__)
        self._diag_enabled = os.environ.get("TORCHSPARSE_DIAG", "0") == "1"
        self._diag_max_steps = int(os.environ.get("TORCHSPARSE_DIAG_MAX_STEPS", "20"))
        self._diag_step = 0

        self.in_channels = in_channels
        self.base_channels = base_channels
        self.use_unet = use_unet
        self.bev_channels = bev_channels
        self.use_checkpoint = use_checkpoint

        if use_unet:
            # U-Net 架构
            if in_channels_list is None:
                in_channels_list = [base_channels, base_channels * 2, base_channels * 4, base_channels * 8]
            if num_blocks_list is None:
                num_blocks_list = [2, 2, 2, 2]
            if voxel_size is None:
                # 默认使用标准 NuScenes OCC 网格尺寸 [X, Y, Z]
                # 注意：这应该与 labels.npz 中的 semantics shape 一致
                voxel_size = [200, 200, 16]

            self.in_channels_list = in_channels_list
            self.voxel_size = voxel_size

            # Encoder Path: s1, s1s2, s2s4, s4s8
            self.s1 = nn.Sequential(
                nn.Identity(),
                *[
                    SparseResBlock(
                        in_channels_list[0],
                        in_channels_list[0],
                        kernel_size=kernel_size,
                    )
                    for _ in range(num_blocks_list[0])
                ],
            )
            self.s1s2 = nn.Sequential(
                BasicConvolutionBlock(in_channels_list[0], in_channels_list[1], ks=2, stride=2),
                *[
                    SparseResBlock(
                        in_channels_list[1],
                        in_channels_list[1],
                        kernel_size=kernel_size,
                    )
                    for _ in range(num_blocks_list[1])
                ],
            )
            self.s2s4 = nn.Sequential(
                BasicConvolutionBlock(in_channels_list[1], in_channels_list[2], ks=2, stride=2),
                *[
                    SparseResBlock(
                        in_channels_list[2],
                        in_channels_list[2],
                        kernel_size=kernel_size,
                    )
                    for _ in range(num_blocks_list[2])
                ],
            )
            self.s4s8 = nn.Sequential(
                BasicConvolutionBlock(in_channels_list[2], in_channels_list[3], ks=2, stride=2),
                *[
                    SparseResBlock(
                        in_channels_list[3],
                        in_channels_list[3],
                        kernel_size=kernel_size,
                    )
                    for _ in range(num_blocks_list[3])
                ],
            )

            # Bottleneck: DenseNet with MSCA
            self.dense_net = DenseNet(
                in_channels=in_channels_list[3],
                num_blocks=num_dense_blocks,
                out_channels=in_channels_list[3],
            )

            # Decoder Path: 上采样 + Skip Connection
            # Up3: s4 -> s3 (transposed=True 实现上采样)
            self.up3 = nn.Sequential(
                spnn.Conv3d(in_channels_list[3], in_channels_list[2], kernel_size=2, stride=2, transposed=True),
                spnn.BatchNorm(in_channels_list[2]),
                spnn.LeakyReLU(0.1),
            )
            self.fusion3 = nn.Sequential(
                spnn.Conv3d(in_channels_list[2] * 2, in_channels_list[2], kernel_size=1, stride=1),
                spnn.BatchNorm(in_channels_list[2]),
                spnn.LeakyReLU(0.1),
            )

            # Up2: s3 -> s2
            self.up2 = nn.Sequential(
                spnn.Conv3d(in_channels_list[2], in_channels_list[1], kernel_size=2, stride=2, transposed=True),
                spnn.BatchNorm(in_channels_list[1]),
                spnn.LeakyReLU(0.1),
            )
            self.fusion2 = nn.Sequential(
                spnn.Conv3d(in_channels_list[1] * 2, in_channels_list[1], kernel_size=1, stride=1),
                spnn.BatchNorm(in_channels_list[1]),
                spnn.LeakyReLU(0.1),
            )

            # Up1: s2 -> s1
            self.up1 = nn.Sequential(
                spnn.Conv3d(in_channels_list[1], in_channels_list[0], kernel_size=2, stride=2, transposed=True),
                spnn.BatchNorm(in_channels_list[0]),
                spnn.LeakyReLU(0.1),
            )
            self.fusion1 = nn.Sequential(
                spnn.Conv3d(in_channels_list[0] * 2, in_channels_list[0], kernel_size=1, stride=1),
                spnn.BatchNorm(in_channels_list[0]),
                spnn.LeakyReLU(0.1),
            )

            # 输入投影层：支持 Deep Fusion 时 (in_channels + bev_channels) -> in_channels_list[0]
            fusion_in_channels = in_channels + bev_channels
            if fusion_in_channels != in_channels_list[0]:
                self.input_proj = nn.Sequential(
                    spnn.Conv3d(fusion_in_channels, in_channels_list[0], kernel_size=1, stride=1),
                    spnn.BatchNorm(in_channels_list[0]),
                    spnn.LeakyReLU(0.1),
                )
            else:
                self.input_proj = nn.Identity()

            # 输出投影层（确保输出通道数等于 base_channels）
            if in_channels_list[0] != base_channels:
                self.output_proj = nn.Sequential(
                    spnn.Conv3d(in_channels_list[0], base_channels, kernel_size=1, stride=1),
                    spnn.BatchNorm(base_channels),
                    spnn.LeakyReLU(0.1),
                )
            else:
                self.output_proj = nn.Identity()

        else:
            # 简单 ResNet（向后兼容）
            self.input_proj = nn.Identity()
            layers = []
            for i in range(num_layers):
                layers.append(
                    SparseResBlock(base_channels, base_channels, kernel_size=3, stride=1)
                )
            self.sparse_net = nn.Sequential(*layers)
            self.output_proj = nn.Identity()

    def forward(
        self,
        features: torch.Tensor,
        coords: torch.Tensor,
        batch_idxs: Optional[torch.Tensor] = None,
        bev_feats: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """前向传播。

        Args:
            features: 体素特征 [N, C_in]（如语义嵌入）。
            coords: 体素坐标 [N, 3]，约定为 coords[:,0]=X, coords[:,1]=Y, coords[:,2]=Z。
            batch_idxs: 批次索引 [N]（可选），用于 TorchSparse。
            bev_feats: BEV 特征 [B, C_bev, H, W]（可选），用于 Deep Fusion。

        Returns:
            编码后的特征 [N, C_out]（与输入坐标对齐）。
        """
        device = features.device
        N = features.shape[0]
        diag_this = self._diag_enabled and (self._diag_step < self._diag_max_steps)
        diag_id = self._diag_step
        if diag_this:
            self._diag_step += 1

        def _diag_sparse(tag: str, t: SparseTensor) -> None:
            if not diag_this:
                return
            c = t.coords
            if c.numel() == 0:
                self._logger.info(f"[TorchSparseDiag][{diag_id:04d}][{tag}] nnz=0 (empty)")
                return
            x_min, x_max = int(c[:, 0].min().item()), int(c[:, 0].max().item())
            y_min, y_max = int(c[:, 1].min().item()), int(c[:, 1].max().item())
            z_min, z_max = int(c[:, 2].min().item()), int(c[:, 2].max().item())
            b_min, b_max = int(c[:, 3].min().item()), int(c[:, 3].max().item())
            self._logger.info(
                f"[TorchSparseDiag][{diag_id:04d}][{tag}] "
                f"nnz={c.shape[0]} stride={t.stride} "
                f"x=[{x_min},{x_max}] y=[{y_min},{y_max}] z=[{z_min},{z_max}] b=[{b_min},{b_max}]"
            )

        # 构建 TorchSparse SparseTensor
        if batch_idxs is None:
            raise ValueError(
                "batch_idxs is required but got None. "
                "Use voxel_collate_fn to properly batch data, which provides batch_idxs."
            )
        if coords.dim() != 2 or coords.shape[1] != 3:
            raise ValueError(f"coords must be [N,3], got {tuple(coords.shape)}")
        if coords.dtype not in (torch.int32, torch.int64):
            coords = coords.int()
        if batch_idxs.dtype not in (torch.int32, torch.int64):
            batch_idxs = batch_idxs.int()
        cmin = int(coords.min().item())
        cmax = int(coords.max().item())
        if cmin < 0:
            raise ValueError(
                f"coords contains negative values (min={cmin}, max={cmax}). "
                "TorchSparse expects non-negative integer voxel coordinates."
            )
        if cmax > 4096:
            raise ValueError(
                f"coords value too large for stable sparse hashing (max={cmax}). "
                "Check voxel coordinate normalization/range."
            )
        if diag_this:
            bmin = int(batch_idxs.min().item())
            bmax = int(batch_idxs.max().item())
            self._logger.info(
                f"[TorchSparseDiag][{diag_id:04d}][input] "
                f"N={N} featC={features.shape[1]} "
                f"coord_range=({cmin},{cmax}) batch_range=({bmin},{bmax})"
            )

        # 强制局部关闭 autocast，建立纯 FP32 隔离区。
        with torch.amp.autocast("cuda", enabled=False):
            features_fp32 = features.float()
            bev_feats_fp32 = bev_feats.float() if bev_feats is not None else None

            # Deep Fusion：从 BEV 特征图按体素坐标采样，并与 features 拼接
            if bev_feats_fp32 is not None and self.use_unet:
                h, w = BEV_GRID_HW[0], BEV_GRID_HW[1]
                grid = _bev_grid_from_coords(coords, h=h, w=w).to(device)
                bev_sampled_list = []
                batch_ids = batch_idxs.flatten().unique(sorted=True)
                for b in batch_ids:
                    b_val = int(b.item()) if isinstance(b, torch.Tensor) else int(b)
                    mask_b = batch_idxs.flatten() == b
                    grid_b = grid[mask_b].reshape(1, -1, 1, 2)
                    out_b = F.grid_sample(
                        bev_feats_fp32[b_val : b_val + 1],
                        grid_b,
                        mode="bilinear",
                        padding_mode="zeros",
                        align_corners=True,
                    )
                    bev_sampled_list.append(out_b.squeeze(0).squeeze(-1).T)
                bev_sampled = torch.cat(bev_sampled_list, dim=0)
                features_fp32 = torch.cat([features_fp32, bev_sampled], dim=-1)
            elif self.use_unet and bev_feats_fp32 is None:
                raise ValueError(
                    "SparseEncoder(use_unet=True) requires bev_feats for Deep Fusion. "
                    "Provide bev_map in the data pipeline and pass bev_feats from BEVFeatureEncoder."
                )

            # TorchSparse SparseTensor 坐标格式: [N, 4] = [x, y, z, batch_idx]
            coords_ts = torch.cat([coords.int(), batch_idxs.unsqueeze(1).int()], dim=1)
            x = SparseTensor(feats=features_fp32, coords=coords_ts)
            x_input_coords = coords_ts.clone()
            _diag_sparse("x_in", x)

            if self.use_unet:
                x = self.input_proj(x)
                _diag_sparse("input_proj", x)
                x1 = self.s1(x)
                _diag_sparse("s1", x1)
                _diag_sparse("kmap_in_s1s2", x1)
                x2 = self.s1s2(x1)
                _diag_sparse("s2", x2)
                _diag_sparse("kmap_in_s2s4", x2)
                x3 = self.s2s4(x2)
                _diag_sparse("s4", x3)
                _diag_sparse("kmap_in_s4s8", x3)
                x4 = self.s4s8(x3)
                _diag_sparse("s8_pre_dense", x4)

                bn_shape = [
                    self.voxel_size[0] // 8,
                    self.voxel_size[1] // 8,
                    self.voxel_size[2] // 8,
                ]
                if self.use_checkpoint and x4.feats.requires_grad:
                    feats_in = x4.feats
                    coords_in = x4.coords
                    stride_in = x4.stride

                    def _run_dense(f: torch.Tensor) -> torch.Tensor:
                        sp = SparseTensor(feats=f, coords=coords_in, stride=stride_in)
                        sp_out = self.dense_net(sp, voxel_shape=bn_shape)
                        return sp_out.feats

                    feats_out = cp.checkpoint(_run_dense, feats_in, use_reentrant=False)
                    x4 = SparseTensor(feats=feats_out, coords=coords_in, stride=stride_in)
                else:
                    x4 = self.dense_net(x4, voxel_shape=bn_shape)
                _diag_sparse("s8_post_dense", x4)

                x4_up = self.up3(x4)
                x3_cat = torchsparse.cat([x4_up, x3])
                x3_fused = self.fusion3(x3_cat)
                _diag_sparse("dec_s4", x3_fused)

                x3_up = self.up2(x3_fused)
                x2_cat = torchsparse.cat([x3_up, x2])
                x2_fused = self.fusion2(x2_cat)
                _diag_sparse("dec_s2", x2_fused)

                x2_up = self.up1(x2_fused)
                x1_cat = torchsparse.cat([x2_up, x1])
                x1_fused = self.fusion1(x1_cat)
                x_out = self.output_proj(x1_fused)
                _diag_sparse("x_out", x_out)
            else:
                raise ValueError(
                    "SparseEncoder(use_unet=False) is deprecated. "
                    "Use use_unet=True with bev_feats for the full U-Net + Deep Fusion pipeline."
                )

            return features_at_coordinates(x_out, x_input_coords)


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


# ============================================================================
# spconv 2.x 工具函数（与 TorchSparse 版本的工具函数功能一致）
# ============================================================================


def sparse_to_dense_spconv(
    sp: "spconv.SparseConvTensor",
    batch_size: int,
    shape_xyz: Tuple[int, int, int],
) -> torch.Tensor:
    """将 spconv SparseConvTensor 转为 Dense Tensor [B, C, X, Y, Z]。

    功能等价于 sparse_to_dense（TorchSparse 版本）。

    Args:
        sp: spconv SparseConvTensor，indices 格式 [b, z, y, x]。
        batch_size: 批量大小。
        shape_xyz: 物理空间形状 (X, Y, Z)。

    Returns:
        Dense tensor [B, C, X, Y, Z]。
    """
    X, Y, Z = shape_xyz
    C = sp.features.shape[1]
    dense = torch.zeros(
        batch_size, C, X, Y, Z,
        device=sp.features.device, dtype=sp.features.dtype,
    )
    b = sp.indices[:, 0].long()
    z = sp.indices[:, 1].long()
    y = sp.indices[:, 2].long()
    x = sp.indices[:, 3].long()
    dense[b, :, x, y, z] = sp.features
    return dense


def dense_to_sparse_spconv(
    dense: torch.Tensor,
    sp_ref: "spconv.SparseConvTensor",
) -> "spconv.SparseConvTensor":
    """将 Dense Tensor 写回 spconv SparseConvTensor（保留原始稀疏结构）。

    功能等价于 dense_to_sparse（TorchSparse 版本），但只在
    sp_ref 的已有非零位置提取特征，不创建新坐标。

    Args:
        dense: Dense tensor [B, C, X, Y, Z]。
        sp_ref: 参考稀疏张量（提供 indices 和 spatial_shape）。

    Returns:
        新的 spconv SparseConvTensor。
    """
    b = sp_ref.indices[:, 0].long()
    z = sp_ref.indices[:, 1].long()
    y = sp_ref.indices[:, 2].long()
    x = sp_ref.indices[:, 3].long()
    new_feats = dense[b, :, x, y, z]
    return sp_ref.replace_feature(new_feats)


class DenseNetSpconv(nn.Module):
    """DenseNet Bottleneck — spconv 2.x 版本。

    功能等价于 DenseNet（TorchSparse 版本）。
    在最低分辨率处进行 Sparse→Dense→MSCA Attention→Sparse 的全局上下文聚合。
    """

    def __init__(
        self,
        in_channels: int = 128,
        num_blocks: int = 3,
        out_channels: Optional[int] = None,
    ) -> None:
        super().__init__()
        if out_channels is None:
            out_channels = in_channels
        self.layers = nn.ModuleList([
            MSCABlock(dim=in_channels) for _ in range(num_blocks)
        ])

    def forward(
        self,
        sp: "spconv.SparseConvTensor",
        batch_size: int,
        shape_xyz: Tuple[int, int, int],
    ) -> "spconv.SparseConvTensor":
        """前向传播。

        Args:
            sp: 输入 spconv SparseConvTensor。
            batch_size: 批量大小。
            shape_xyz: 物理空间形状 (X, Y, Z) 对应该分辨率。

        Returns:
            输出 spconv SparseConvTensor（保留原始稀疏结构）。
        """
        dense = sparse_to_dense_spconv(sp, batch_size, shape_xyz)
        for layer in self.layers:
            dense = layer(dense)
        return dense_to_sparse_spconv(dense, sp)


class SparseEncoderSpconv(nn.Module):
    """Sparse 3D encoder using spconv 2.x backend (full U-Net path).

    与 TorchSparse 版本（SparseEncoder）保持同等结构语义：
    - Encoder: s1 -> s2 -> s4 -> s8
    - Bottleneck: Dense MSCA
    - Decoder: inverse conv + skip fusion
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
        num_dense_blocks: int = 3,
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

            # dense bottleneck
            self.dense_net = DenseNetSpconv(
                in_channels=in_channels_list[3],
                num_blocks=num_dense_blocks,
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
        with torch.amp.autocast("cuda", enabled=False):
            feats_fp32 = features.float()
            bev_fp32 = bev_feats.float() if bev_feats is not None else None

            if bev_fp32 is not None:
                h, w = BEV_GRID_HW
                grid = _bev_grid_from_coords(coords, h=h, w=w).to(device)
                sampled = []
                for b in batch_idxs.flatten().unique(sorted=True):
                    b_val = int(b.item())
                    mask_b = batch_idxs.flatten() == b
                    grid_b = grid[mask_b].reshape(1, -1, 1, 2)
                    out_b = F.grid_sample(
                        bev_fp32[b_val:b_val + 1],
                        grid_b,
                        mode="bilinear",
                        padding_mode="zeros",
                        align_corners=True,
                    )
                    sampled.append(out_b.squeeze(0).squeeze(-1).T)
                bev_sampled = torch.cat(sampled, dim=0)
                feats_fp32 = torch.cat([feats_fp32, bev_sampled], dim=-1)
            else:
                feats_fp32 = feats_fp32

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
                features=feats_fp32,
                indices=idx_zyxb,
                spatial_shape=spatial_shape,
                batch_size=batch_size,
            )
            if bev_fp32 is not None:
                x = self.input_proj_with_bev(x)
            else:
                x = self.input_proj_no_bev(x)

            if self.use_unet:
                s1 = self.s1(x)
                s2 = self.s2(self.s1s2(s1))
                s4 = self.s4(self.s2s4(s2))
                s8 = self.s8(self.s4s8(s4))

                # dense bottleneck (Sparse→Dense→MSCA→Sparse)
                s8_shape_zyx = [int(v) for v in s8.spatial_shape]
                bn_shape_xyz = (s8_shape_zyx[2], s8_shape_zyx[1], s8_shape_zyx[0])
                s8 = self.dense_net(s8, batch_size, bn_shape_xyz)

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
