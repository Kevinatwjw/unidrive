"""通用构建块。

[Layers] Common Building Blocks (ResBlocks, PosEmbed, etc.)
包含所有可复用的 nn.Module 构建块。

支持两套稀疏卷积后端：
- TorchSparse v2.x：坐标格式 [x, y, z, batch_idx]
- spconv 2.x：坐标格式 [batch_idx, z, y, x]

每个稀疏卷积块都有对应的双版本：
- TorchSparse 版本（后缀无 / 前缀 TS）：BasicConvolutionBlock, SparseResBlock, TSDropPath
- spconv 版本（后缀 Spconv）：BasicConvolutionBlockSpconv, SparseResBlockSpconv, SpconvDropPath

Open-source reuse references:
- COTR (occupancy transformer baseline):
  https://github.com/NotACracker/COTR
- MMDetection3D (sparse convolution ecosystem conventions):
  https://github.com/open-mmlab/mmdetection3d
"""

from typing import Callable, Optional, Type

import torch
import torch.nn as nn
from torch import Tensor

try:
    import torchsparse
    import torchsparse.nn as spnn
    from torchsparse import SparseTensor
except ImportError:
    torchsparse = None
    spnn = None
    SparseTensor = None

import spconv.pytorch as spconv


from mmengine.model import BaseModule
from mmcv.cnn import build_norm_layer
from mmcv.cnn.bricks import DropPath


# ============================================================================
# 2D ResNet 基础组件（来自标准 ResNet 实现）
# ============================================================================


def conv3x3(
    in_planes: int, out_planes: int, stride: int = 1, groups: int = 1, dilation: int = 1
) -> nn.Conv2d:
    """3x3 convolution with padding."""
    return nn.Conv2d(
        in_planes,
        out_planes,
        kernel_size=3,
        stride=stride,
        padding=dilation,
        groups=groups,
        bias=False,
        dilation=dilation,
    )


def conv1x1(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv2d:
    """1x1 convolution."""
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)


class BasicBlock2D(nn.Module):
    """2D 基础残差块（标准 ResNet BasicBlock）。

    这是最宝贵的积木，完全复用标准 ResNet 实现。
    用于构建等分辨率（stride=1）的 BEV 编码器。
    """

    expansion: int = 1

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
        groups: int = 1,
        base_width: int = 64,
        dilation: int = 1,
        norm_layer: Optional[Callable[..., nn.Module]] = None,
    ) -> None:
        """初始化 2D 基础残差块。

        Args:
            inplanes: 输入通道数。
            planes: 输出通道数。
            stride: 步长（通常为 1，保持分辨率）。
            downsample: 下采样层（用于残差连接）。
            groups: 分组卷积组数（BasicBlock 只支持 groups=1）。
            base_width: 基础宽度（BasicBlock 只支持 base_width=64）。
            dilation: 膨胀率（BasicBlock 不支持 dilation > 1）。
            norm_layer: 归一化层（默认 BatchNorm2d）。
        """
        super(BasicBlock2D, self).__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        if groups != 1 or base_width != 64:
            raise ValueError("BasicBlock2D only supports groups=1 and base_width=64")
        if dilation > 1:
            raise NotImplementedError("Dilation > 1 not supported in BasicBlock2D")

        # Both self.conv1 and self.downsample layers downsample the input when stride != 1
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = norm_layer(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = norm_layer(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: Tensor) -> Tensor:
        """前向传播。

        Args:
            x: 输入特征图 [B, C_in, H, W]。

        Returns:
            输出特征图 [B, C_out, H, W]。
        """
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


class Bottleneck2D(nn.Module):
    """2D Bottleneck 残差块（标准 ResNet Bottleneck）。

    可选组件，用于构建更深的 BEV 网络。
    """

    expansion: int = 4

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
        groups: int = 1,
        base_width: int = 64,
        dilation: int = 1,
        norm_layer: Optional[Callable[..., nn.Module]] = None,
    ) -> None:
        """初始化 2D Bottleneck 残差块。

        Args:
            inplanes: 输入通道数。
            planes: 输出通道数（实际输出为 planes * expansion）。
            stride: 步长。
            downsample: 下采样层。
            groups: 分组卷积组数。
            base_width: 基础宽度。
            dilation: 膨胀率。
            norm_layer: 归一化层。
        """
        super(Bottleneck2D, self).__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        width = int(planes * (base_width / 64.0)) * groups

        # Both self.conv2 and self.downsample layers downsample the input when stride != 1
        self.conv1 = conv1x1(inplanes, width)
        self.bn1 = norm_layer(width)
        self.conv2 = conv3x3(width, width, stride, groups, dilation)
        self.bn2 = norm_layer(width)
        self.conv3 = conv1x1(width, planes * self.expansion)
        self.bn3 = norm_layer(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: Tensor) -> Tensor:
        """前向传播。

        Args:
            x: 输入特征图 [B, C_in, H, W]。

        Returns:
            输出特征图 [B, C_out, H, W]。
        """
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


# ============================================================================
# 稀疏卷积辅助函数（Drop Path）- TorchSparse 版本
# ============================================================================


def drop_path_sparse(x: SparseTensor, drop_prob: float = 0.0, training: bool = False) -> SparseTensor:
    """Drop paths (Stochastic Depth) per sample for TorchSparse tensors."""
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.feats.shape[0],) + (1,) * (x.feats.ndim - 1)
    random_tensor = keep_prob + torch.rand(shape, dtype=x.feats.dtype, device=x.feats.device)
    random_tensor.floor_()
    output_feats = x.feats.div(keep_prob) * random_tensor
    return SparseTensor(feats=output_feats, coords=x.coords, stride=x.stride)


class TSDropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample for TorchSparse tensors."""

    def __init__(self, drop_prob: Optional[float] = None) -> None:
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: SparseTensor) -> SparseTensor:
        return drop_path_sparse(x, self.drop_prob, self.training)


# ============================================================================
# Dense Attention Blocks (from SUGOcc mink.py)
# ============================================================================


class AttentionModule3D(BaseModule):
    """3D 注意力模块（Multi-Scale Cross-Axis Attention）。

    通过多尺度深度可分离卷积捕获空间注意力。

    输入约定：
        x shape: [B, C, X, Y, Z]
        - X = 车头方向 (dim=2)
        - Y = 车辆左侧 (dim=3)
        - Z = 高度方向 (dim=4)

    卷积核方向：
        - (7, 1, 1): 沿 X 轴（车头方向）卷积
        - (1, 7, 1): 沿 Y 轴（左右方向）卷积
        - (1, 1, 3): 沿 Z 轴（高度方向）卷积
    """

    def __init__(self, dim: int) -> None:
        """初始化 3D 注意力模块。

        Args:
            dim: 特征维度。
        """
        super().__init__()
        # Multi-scale depthwise convolutions
        # 基础卷积: (X, Y, Z) = (5, 5, 3)
        self.conv0 = nn.Conv3d(dim, dim, (5, 5, 3), padding=(2, 2, 1), groups=dim)
        # Scale 0: 沿 Y 轴 -> 沿 X 轴 -> 沿 Z 轴
        self.conv0_1 = nn.Conv3d(dim, dim, (1, 7, 1), padding=(0, 3, 0), groups=dim)  # Y 轴
        self.conv0_2 = nn.Conv3d(dim, dim, (7, 1, 1), padding=(3, 0, 0), groups=dim)  # X 轴
        self.conv0_3 = nn.Conv3d(dim, dim, (1, 1, 3), padding=(0, 0, 1), groups=dim)  # Z 轴

        self.conv1_1 = nn.Conv3d(dim, dim, (1, 11, 1), padding=(0, 5, 0), groups=dim)
        self.conv1_2 = nn.Conv3d(dim, dim, (11, 1, 1), padding=(5, 0, 0), groups=dim)
        self.conv1_3 = nn.Conv3d(dim, dim, (1, 1, 3), padding=(0, 0, 1), groups=dim)

        self.conv2_1 = nn.Conv3d(dim, dim, (1, 15, 1), padding=(0, 7, 0), groups=dim)
        self.conv2_2 = nn.Conv3d(dim, dim, (15, 1, 1), padding=(7, 0, 0), groups=dim)
        self.conv2_3 = nn.Conv3d(dim, dim, (1, 1, 3), padding=(0, 0, 1), groups=dim)
        self.conv3 = nn.Conv3d(dim, dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播。

        Args:
            x: 输入特征 [B, C, X, Y, Z]。

        Returns:
            注意力加权后的特征 [B, C, X, Y, Z]。
        """
        u = x.clone()
        attn = self.conv0(x)

        attn_0 = self.conv0_1(attn)
        attn_0 = self.conv0_2(attn_0)
        attn_0 = self.conv0_3(attn_0)

        attn_1 = self.conv1_1(attn)
        attn_1 = self.conv1_2(attn_1)
        attn_1 = self.conv1_3(attn_1)

        attn_2 = self.conv2_1(attn)
        attn_2 = self.conv2_2(attn_2)
        attn_2 = self.conv2_3(attn_2)

        attn = attn + attn_0 + attn_1 + attn_2
        attn = self.conv3(attn)

        return attn * u


class SpatialAttention3D(BaseModule):
    """3D 空间注意力模块（Spatial Attention with Gating Unit）。"""

    def __init__(self, d_model: int) -> None:
        """初始化空间注意力模块。

        Args:
            d_model: 特征维度。
        """
        super().__init__()
        self.d_model = d_model
        self.proj_1 = nn.Conv3d(d_model, d_model, 1)
        self.activation = nn.GELU()
        self.spatial_gating_unit = AttentionModule3D(d_model)
        self.proj_2 = nn.Conv3d(d_model, d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播。

        Args:
            x: 输入特征 [B, C, X, Y, Z]。

        Returns:
            注意力加权后的特征 [B, C, X, Y, Z]。
        """
        shortcut = x.clone()
        x = self.proj_1(x)
        x = self.activation(x)
        x = self.spatial_gating_unit(x)
        x = self.proj_2(x)
        x = x + shortcut
        return x


class DWConv(nn.Module):
    """深度可分离卷积（Depthwise Convolution）。"""

    def __init__(self, dim: int = 768) -> None:
        """初始化深度可分离卷积。

        Args:
            dim: 特征维度。
        """
        super().__init__()
        self.dwconv = nn.Conv3d(dim, dim, 3, 1, 1, bias=True, groups=dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播。

        Args:
            x: 输入特征 [B, C, X, Y, Z]。

        Returns:
            卷积后的特征 [B, C, X, Y, Z]。
        """
        return self.dwconv(x)


class Mlp(BaseModule):
    """MLP 模块（用于 Transformer-style blocks）。"""

    def __init__(
        self,
        in_features: int,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
        act_layer: Type[nn.Module] = nn.GELU,
        drop: float = 0.0,
    ) -> None:
        """初始化 MLP 模块。

        Args:
            in_features: 输入特征维度。
            hidden_features: 隐藏层特征维度（默认等于 in_features）。
            out_features: 输出特征维度（默认等于 in_features）。
            act_layer: 激活函数类型。
            drop: Dropout 比率。
        """
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Conv3d(in_features, hidden_features, 1)
        self.dwconv = DWConv(hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Conv3d(hidden_features, out_features, 1)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播。

        Args:
            x: 输入特征 [B, C, X, Y, Z]。

        Returns:
            MLP 输出特征 [B, C, X, Y, Z]。
        """
        x = self.fc1(x)
        x = self.dwconv(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class MSCABlock(BaseModule):
    """Multi-Scale Cross-Axis Attention Block（MSCA Block）。

    用于 Dense Bottleneck 的全局上下文聚合，提供极大的感受野。
    """

    def __init__(
        self,
        dim: int,
        mlp_ratio: float = 4.0,
        drop: float = 0.0,
        drop_path: float = 0.0,
        act_layer: Type[nn.Module] = nn.GELU,
        norm_cfg: Optional[dict] = None,
    ) -> None:
        """初始化 MSCA Block。

        Args:
            dim: 特征维度。
            mlp_ratio: MLP 隐藏层维度与输入维度的比率。
            drop: Dropout 比率。
            drop_path: Drop path 比率。
            act_layer: 激活函数类型。
            norm_cfg: 归一化层配置（默认 SyncBN）。
        """
        super().__init__()
        if norm_cfg is None:
            norm_cfg = dict(type="SyncBN", requires_grad=True)
        if build_norm_layer is None:
            raise ImportError("mmcv is required for MSCABlock. Please install mmcv.")

        self.norm1 = build_norm_layer(norm_cfg, dim)[1]
        self.attn = SpatialAttention3D(dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = build_norm_layer(norm_cfg, dim)[1]
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
        layer_scale_init_value = 1e-2
        self.layer_scale_1 = nn.Parameter(
            layer_scale_init_value * torch.ones((dim)), requires_grad=True
        )
        self.layer_scale_2 = nn.Parameter(
            layer_scale_init_value * torch.ones((dim)), requires_grad=True
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播。

        Args:
            x: 输入特征 [B, C, X, Y, Z]。

        Returns:
            输出特征 [B, C, X, Y, Z]。
        """
        B, C, X, Y, Z = x.shape
        x = x + self.drop_path(
            self.layer_scale_1.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1) * self.attn(self.norm1(x))
        )
        x = x + self.drop_path(
            self.layer_scale_2.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1) * self.mlp(self.norm2(x))
        )
        x = x.view(B, C, X, Y, Z)
        return x


# ============================================================================
# 稀疏卷积块（TorchSparse 版本：标准 3x3 卷积）
# ============================================================================


class BasicConvolutionBlock(nn.Module):
    """基础稀疏卷积块（用于下采样）- TorchSparse 版本。"""

    def __init__(
        self, inc: int, outc: int, ks: int = 3, stride: int = 1, dilation: int = 1
    ) -> None:
        """初始化基础卷积块。

        Args:
            inc: 输入通道数。
            outc: 输出通道数。
            ks: 卷积核大小。
            stride: 步长。
            dilation: 膨胀率。
        """
        super().__init__()
        self.net = nn.Sequential(
            spnn.Conv3d(inc, outc, kernel_size=ks, dilation=dilation, stride=stride),
            spnn.BatchNorm(outc),
            spnn.LeakyReLU(0.1),
        )

    def forward(self, x: SparseTensor) -> SparseTensor:
        """前向传播。

        Args:
            x: 输入稀疏张量。

        Returns:
            输出稀疏张量。
        """
        return self.net(x)


class SparseResBlock(BaseModule):
    """稀疏残差块（TorchSparse 版本：标准 3x3 卷积）。

    已从 MinkowskiEngine 迁移到 TorchSparse v2.x：
    - 移除 Hyper Cross Kernel，使用标准 3x3 卷积
    - 移除 expand_coords 逻辑（TorchSparse 不支持）
    - stride=1 时为 Submanifold 卷积（不生成新点）
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        dilation: int = 1,
        drop_path: float = 0.0,
        # 以下参数保留接口兼容性但不再使用
        cross_kernel: bool = False,
        expand_coords: bool = False,
        voxel_range: Optional[list] = None,
        D: int = 3,
        ks: int = None,  # 别名，兼容旧代码
    ) -> None:
        """初始化稀疏残差块。

        Args:
            in_channels: 输入通道数。
            out_channels: 输出通道数。
            kernel_size: 卷积核大小，默认 3。
            stride: 步长。
            dilation: 膨胀率。
            drop_path: Drop path 比率。
            cross_kernel: 已弃用（TorchSparse 不支持 Hyper Cross）。
            expand_coords: 已弃用（TorchSparse 不支持）。
            voxel_range: 已弃用。
            D: 已弃用（TorchSparse 仅支持 3D）。
            ks: kernel_size 的别名，兼容旧代码。
        """
        super().__init__()

        # 兼容旧代码：ks 参数别名
        if ks is not None:
            kernel_size = ks

        # 警告弃用参数
        if cross_kernel:
            import warnings
            warnings.warn(
                "cross_kernel=True is deprecated in TorchSparse version. "
                "Using standard 3x3 convolution instead.",
                DeprecationWarning,
            )
        if expand_coords:
            import warnings
            warnings.warn(
                "expand_coords=True is deprecated in TorchSparse version. "
                "TorchSparse Conv3d does not support coordinate expansion.",
                DeprecationWarning,
            )

        self.drop_path = TSDropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        # 主网络路径：标准 2 层卷积
        self.net = nn.Sequential(
            spnn.Conv3d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, dilation=dilation),
            spnn.BatchNorm(out_channels),
            spnn.LeakyReLU(0.1),
            spnn.Conv3d(out_channels, out_channels, kernel_size=kernel_size, stride=1, dilation=dilation),
            spnn.BatchNorm(out_channels),
        )

        # 残差连接
        if in_channels == out_channels and stride == 1:
            self.downsample = nn.Identity()
        else:
            self.downsample = nn.Sequential(
                spnn.Conv3d(in_channels, out_channels, kernel_size=1, stride=stride),
                spnn.BatchNorm(out_channels),
            )

        self.relu = spnn.LeakyReLU(0.1)

    def forward(self, x: SparseTensor) -> SparseTensor:
        """前向传播。

        Args:
            x: 输入稀疏张量。

        Returns:
            输出稀疏张量。
        """
        identity = self.downsample(x)
        out = self.net(x)
        out = self.drop_path(out)
        # TorchSparse v2 支持直接相加，自动对齐坐标
        out = self.relu(out + identity)
        return out


# ============================================================================
# 稀疏卷积块（spconv 2.x 版本）
# 与 TorchSparse 版本功能完全一致，使用 spconv API 重新实现。
#
# 关键 API 差异:
# - spconv.SubMConv3d: stride=1 子流形卷积（不生成新坐标）
# - spconv.SparseConv3d: 常规稀疏卷积（stride>1 时下采样）
# - spconv.SparseInverseConv3d: 反卷积（上采样）
# - nn.BatchNorm1d 替代 spnn.BatchNorm
# - spconv.SparseConvTensor.replace_feature() 替代直接赋值
# - indice_key: spconv 用于缓存稀疏索引的键名
# ============================================================================


def drop_path_spconv(
    x: "spconv.SparseConvTensor",
    drop_prob: float = 0.0,
    training: bool = False,
) -> "spconv.SparseConvTensor":
    """Drop paths (Stochastic Depth) per sample for spconv SparseConvTensor."""
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.features.shape[0],) + (1,) * (x.features.ndim - 1)
    random_tensor = keep_prob + torch.rand(
        shape, dtype=x.features.dtype, device=x.features.device,
    )
    random_tensor.floor_()
    new_feats = x.features.div(keep_prob) * random_tensor
    return x.replace_feature(new_feats)


class SpconvDropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample for spconv SparseConvTensor.

    功能等价于 TSDropPath（TorchSparse 版本）。
    """

    def __init__(self, drop_prob: Optional[float] = None) -> None:
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: "spconv.SparseConvTensor") -> "spconv.SparseConvTensor":
        return drop_path_spconv(x, self.drop_prob, self.training)


class BasicConvolutionBlockSpconv(nn.Module):
    """基础稀疏卷积块（用于下采样）- spconv 2.x 版本。

    功能等价于 BasicConvolutionBlock（TorchSparse 版本）。
    stride=1 时使用 SubMConv3d，stride>1 时使用 SparseConv3d。
    """

    def __init__(
        self,
        inc: int,
        outc: int,
        ks: int = 3,
        stride: int = 1,
        dilation: int = 1,
        indice_key: Optional[str] = None,
    ) -> None:
        super().__init__()
        if spconv is None:
            raise ImportError("spconv is required for BasicConvolutionBlockSpconv.")
        p = ks // 2
        if stride == 1:
            conv = spconv.SubMConv3d(
                inc, outc,
                kernel_size=ks, padding=p, dilation=dilation, bias=False,
                indice_key=indice_key,
            )
        else:
            conv = spconv.SparseConv3d(
                inc, outc,
                kernel_size=ks, stride=stride, dilation=dilation, bias=False,
                indice_key=indice_key,
            )
        self.conv = conv
        self.bn = nn.BatchNorm1d(outc)
        self.act = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, x: "spconv.SparseConvTensor") -> "spconv.SparseConvTensor":
        out = self.conv(x)
        out = out.replace_feature(self.bn(out.features))
        out = out.replace_feature(self.act(out.features))
        return out


class SparseResBlockSpconv(nn.Module):
    """稀疏残差块 - spconv 2.x 版本。

    功能等价于 SparseResBlock（TorchSparse 版本）：
    - 2 层卷积 + BatchNorm + LeakyReLU
    - 残差连接（通道或分辨率不匹配时通过 1x1 conv 对齐）
    - 可选 Drop Path（Stochastic Depth）

    stride=1 时两层都用 SubMConv3d；stride>1 时第一层用 SparseConv3d 下采样。
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        dilation: int = 1,
        drop_path: float = 0.0,
        indice_key: Optional[str] = None,
        # 以下参数保留接口兼容性但不再使用
        cross_kernel: bool = False,
        expand_coords: bool = False,
        voxel_range: Optional[list] = None,
        D: int = 3,
        ks: int = None,
    ) -> None:
        super().__init__()
        if spconv is None:
            raise ImportError("spconv is required for SparseResBlockSpconv.")
        if ks is not None:
            kernel_size = ks

        self.drop_path = (
            SpconvDropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        )

        p = kernel_size // 2
        ik_main = indice_key or "spres"
        ik_ds = f"{ik_main}_ds" if indice_key else None

        if stride == 1:
            self.conv1 = spconv.SubMConv3d(
                in_channels, out_channels,
                kernel_size=kernel_size, padding=p, dilation=dilation,
                bias=False, indice_key=f"{ik_main}_0",
            )
        else:
            self.conv1 = spconv.SparseConv3d(
                in_channels, out_channels,
                kernel_size=kernel_size, stride=stride, dilation=dilation,
                bias=False, indice_key=f"{ik_main}_0",
            )
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.act1 = nn.LeakyReLU(0.1, inplace=True)
        self.conv2 = spconv.SubMConv3d(
            out_channels, out_channels,
            kernel_size=kernel_size, padding=p, dilation=dilation,
            bias=False, indice_key=f"{ik_main}_1",
        )
        self.bn2 = nn.BatchNorm1d(out_channels)

        if in_channels == out_channels and stride == 1:
            self.downsample = None
        else:
            if stride == 1:
                self.downsample = spconv.SparseSequential(
                    spconv.SubMConv3d(
                        in_channels, out_channels,
                        kernel_size=1, bias=False, indice_key=ik_ds,
                    ),
                    nn.BatchNorm1d(out_channels),
                )
            else:
                self.downsample = spconv.SparseSequential(
                    spconv.SparseConv3d(
                        in_channels, out_channels,
                        kernel_size=1, stride=stride, bias=False, indice_key=ik_ds,
                    ),
                    nn.BatchNorm1d(out_channels),
                )

        self.act_out = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, x: "spconv.SparseConvTensor") -> "spconv.SparseConvTensor":
        if self.downsample is not None:
            identity = self.downsample(x)
        else:
            identity = x

        out = self.conv1(x)
        out = out.replace_feature(self.bn1(out.features))
        out = out.replace_feature(self.act1(out.features))
        out = self.conv2(out)
        out = out.replace_feature(self.bn2(out.features))
        out = self.drop_path(out)
        out = out.replace_feature(out.features + identity.features)
        out = out.replace_feature(self.act_out(out.features))
        return out


class SinusoidalPositionalEncoding(nn.Module):
    """高频位置编码器（NeRF-style PE）。

    PyTorch implementation of NeRF's positional encoding.
    Captures high-frequency geometry details by mapping low-dim coords to high-dim harmonic space.
    通过正弦/余弦函数将低维坐标映射到高维空间，引入高频信号以捕捉细节。
    解决深度神经网络的光谱偏差（Spectral Bias）问题。
    """

    def __init__(
        self,
        input_dim: int = 3,
        num_freqs: int = 10,
        min_freq_log2: int = 0,
        max_freq_log2: Optional[int] = None,
        include_input: bool = True,
        log_sampling: bool = True,
    ) -> None:
        """初始化正弦位置编码器。

        Args:
            input_dim: 输入维度（通常是 3: x, y, z）。
            num_freqs: 频率带数量（L）。NeRF 论文中使用了 10。
            min_freq_log2: 最小频率的对数（以2为底），默认 0。
            max_freq_log2: 最大频率的对数（以2为底），默认 num_freqs - 1.0。
            include_input: 是否把原始坐标拼接在前面。
            log_sampling: 是否使用对数采样（True）或线性采样（False）。
        """
        super().__init__()
        self.input_dim = input_dim
        self.num_freqs = num_freqs
        self.include_input = include_input

        # 计算输出维度: Input + (Sin + Cos) * Freqs * Input
        self.out_dim = input_dim * (1 if include_input else 0) + input_dim * 2 * num_freqs

        if max_freq_log2 is None:
            max_freq_log2 = num_freqs - 1.0

        # 定义频率带
        if log_sampling:
            # 对数采样: 2^0, 2^1, ..., 2^(L-1)
            freq_bands = 2.0 ** torch.linspace(min_freq_log2, max_freq_log2, steps=num_freqs)
        else:
            # 线性采样
            freq_bands = torch.linspace(
                2.0 ** min_freq_log2, 2.0 ** max_freq_log2, steps=num_freqs
            )

        # Register as buffer (not a learnable parameter, but part of state_dict)
        self.register_buffer("freq_bands", freq_bands, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播。

        Args:
            x: 输入坐标 [..., input_dim]，应该在 [-1, 1] 或 [-0.5, 0.5] 之间。

        Returns:
            编码后的特征 [..., out_dim]。
        """
        # freq_bands 是 fp32 buffer；将其对齐到输入 dtype，避免 bf16/fp16
        # autocast 下产生多余的 fp32 中间张量或隐式类型提升。
        freq = self.freq_bands.to(dtype=x.dtype)
        embed = x.unsqueeze(-1) * freq * torch.pi
        sin_part = torch.sin(embed).flatten(start_dim=-2)
        cos_part = torch.cos(embed).flatten(start_dim=-2)

        embed_list = [sin_part, cos_part]

        if self.include_input:
            embed_list.insert(0, x)

        return torch.cat(embed_list, dim=-1)
