"""通用构建块。

[Layers] Common Building Blocks (ResBlocks, PosEmbed, etc.)
包含所有可复用的 nn.Module 构建块。稀疏卷积后端使用 spconv 2.x。

Open-source reuse references:
- COTR (occupancy transformer baseline):
  https://github.com/NotACracker/COTR
- MMDetection3D (sparse convolution ecosystem conventions):
  https://github.com/open-mmlab/mmdetection3d
- DiT (AdaLN-Zero / adaptive layer norm):
  https://github.com/facebookresearch/DiT
"""

from typing import Callable, Optional, Tuple, Type

import torch
import torch.nn as nn
from torch import Tensor

import spconv.pytorch as spconv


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
# 稀疏卷积块（spconv 2.x）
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
    """Drop paths (Stochastic Depth) per sample for spconv SparseConvTensor."""

    def __init__(self, drop_prob: Optional[float] = None) -> None:
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: "spconv.SparseConvTensor") -> "spconv.SparseConvTensor":
        return drop_path_spconv(x, self.drop_prob, self.training)


class BasicConvolutionBlockSpconv(nn.Module):
    """基础稀疏卷积块（用于下采样）- spconv 2.x。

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
    """稀疏残差块 - spconv 2.x。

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


# ============================================================================
# Sparse Bottleneck（替换 Dense MSCA Bottleneck，全程保持 sparse）
# 设计参考：SparseOcc spatially-decomposed sparse kernel，DiT layer scale
# 无 Sparse→Dense 转换，backward 不保存 dense 激活，显存大幅降低
# ============================================================================


class FactorizedSparseConv(nn.Module):
    """Channel-Bottleneck 版 3D 稀疏分解卷积。

    spconv 2.x SubMConv3d 不支持 groups，因此用 channel reduction 替代 depthwise：

        c → [pw_in: c→mid_c] → [1D_x] → [1D_y] → [1D_z] → [pw_out: mid_c→c] → + identity

    各方向 1D conv 在低维空间（mid_c ≪ c）以 groups=1 运行，参数量 O(mid_c² · k)
    而非 O(c² · k)，与 depthwise-separable 设计等价但完全不依赖 groups。

    spconv kernel 格式：(kZ, kY, kX)

    Args:
        c:          输入/输出通道数（等宽）。
        kxy:        XY 平面方向的 kernel size（7 / 11 / 15）。
        kz:         Z 方向 kernel size，BEV 场景 Z 维小，推荐 3。
        indice_key: spconv indice_key 前缀。
        mid_c:      中间通道数（None → max(c//8, 32)）。
    """

    def __init__(
        self, c: int, kxy: int, kz: int, indice_key: str, mid_c: Optional[int] = None
    ) -> None:
        super().__init__()
        mid = mid_c if mid_c is not None else max(c // 8, 32)
        px = kxy // 2
        pz = kz // 2

        # 压缩：c → mid（pointwise，跨通道线性投影）
        self.pw_in = spconv.SparseSequential(
            spconv.SubMConv3d(c, mid, 1, bias=False, indice_key=f"{indice_key}_pi"),
            nn.BatchNorm1d(mid),
            nn.LeakyReLU(0.1, inplace=True),
        )
        # 1D 分解（全通道，groups=1）：conv_x → conv_y → conv_z
        # spconv kernel 格式 (kZ, kY, kX)
        self.conv_x = spconv.SubMConv3d(
            mid, mid, kernel_size=(1, 1, kxy), padding=(0, 0, px),
            bias=False, indice_key=f"{indice_key}_x",
        )
        self.bn_x = nn.BatchNorm1d(mid)
        self.conv_y = spconv.SubMConv3d(
            mid, mid, kernel_size=(1, kxy, 1), padding=(0, px, 0),
            bias=False, indice_key=f"{indice_key}_y",
        )
        self.bn_y = nn.BatchNorm1d(mid)
        self.conv_z = spconv.SubMConv3d(
            mid, mid, kernel_size=(kz, 1, 1), padding=(pz, 0, 0),
            bias=False, indice_key=f"{indice_key}_z",
        )
        self.bn_z = nn.BatchNorm1d(mid)
        self.act = nn.LeakyReLU(0.1, inplace=True)
        # 扩展：mid → c（pointwise，恢复通道）
        self.pw_out = spconv.SparseSequential(
            spconv.SubMConv3d(mid, c, 1, bias=False, indice_key=f"{indice_key}_po"),
            nn.BatchNorm1d(c),
        )
        self.act_out = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, x: "spconv.SparseConvTensor") -> "spconv.SparseConvTensor":
        identity = x
        out = self.pw_in(x)
        # 各方向 1D conv + BN + Act（顺序：X → Y → Z）
        out = self.conv_x(out)
        out = out.replace_feature(self.act(self.bn_x(out.features)))
        out = self.conv_y(out)
        out = out.replace_feature(self.act(self.bn_y(out.features)))
        out = self.conv_z(out)
        out = out.replace_feature(self.act(self.bn_z(out.features)))
        out = self.pw_out(out)
        # 残差连接：+ identity（主通道 skip）
        out = out.replace_feature(self.act_out(out.features + identity.features))
        return out


class SparseBNeck(nn.Module):
    """全稀疏 Bottleneck，替代 DenseNetSpconv（无 Sparse→Dense 转换）。

    堆叠 num_blocks 个 FactorizedSparseConv，每块 kxy 按 [7, 11, 15] 循环递增，
    模拟 MSCABlock 的多尺度感受野但激活内存从 O(B·C·X·Y·Z) → O(N_active·C)。

    不再交替 SparseResBlockSpconv：
    - s8 处 c = base_channels×8 通常 ≥ 512，SparseResBlock(c,c,3³) 单块 ~28M 参数
    - FactorizedSparseConv 内部已含 identity 残差，功能等价

    参数量示例（c=1024, mid_c=128, 3 blocks）：
    - 每个 FactorizedSparseConv: pw_in(1024×128) + 3×1D(128²×k) + pw_out(128×1024) ≈ 0.7M
    - 3 blocks 合计 ≈ 2.1M（原 DenseNetSpconv MSCABlock depthwise: ~0.2M，
      但本方案 groups=1 具备跨通道混合能力，表达力更强）

    设计参考：
    - SparseOcc ECCV 2024: spatially-decomposed sparse conv（受限于 MinkowskiEngine；
      本实现用 spconv 2.x SubMConv3d 原生复现，无需额外 CUDA 扩展）
    - MobileNet v2: inverted residual / channel bottleneck for depthwise-separable
    """

    _KXY = [7, 11, 15]
    _KZ = 3

    def __init__(
        self, c: int, num_blocks: int = 3, mid_c: Optional[int] = None
    ) -> None:
        """
        Args:
            c:         输入/输出通道数。
            num_blocks: FactorizedSparseConv 块数，kxy 按 [7,11,15] 循环。
            mid_c:     各块内部压缩通道数（None → max(c//8, 32)）。
        """
        super().__init__()
        layers: list[nn.Module] = []
        for i in range(num_blocks):
            kxy = self._KXY[i % len(self._KXY)]
            layers.append(FactorizedSparseConv(c, kxy, self._KZ, f"sp_bneck_{i}", mid_c=mid_c))
        self.blocks = nn.ModuleList(layers)

    def forward(self, x: "spconv.SparseConvTensor") -> "spconv.SparseConvTensor":
        for blk in self.blocks:
            x = blk(x)
        return x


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


# ============================================================================
# Conditioning Blocks（条件调制，用于 Transformer decoder）
# ============================================================================


class AdaLNZero(nn.Module):
    """Adaptive LayerNorm-Zero（DiT 风格条件调制）。

    用 voxel 特征向量 cond 调制 query 特征，替代退化的 cross-attention。
    原 cross-attention 以 memory=[N,1,dim]（单 token）为 Key/Value，等价于
    一个线性投影，无法建模非线性条件关系。AdaLN-Zero 通过动态 scale/shift
    调制 LayerNorm，同时用 sigmoid(gate) 控制残差权重，表达力更强。

    Zero-init 策略（与 DiT 一致）：
    - proj 权重/偏置全 0，训练初始 scale=0（有效 scale=1），shift=0，gate=0
    - 初始前向满足 identity residual：x = x + 0 * sublayer(norm(x))

    Args:
        dim:      query 特征维度（被调制的向量）。
        cond_dim: 条件向量维度（voxel feature 维度）。

    References:
        - DiT: Scalable Diffusion Models with Transformers (Peebles & Xie, ICCV 2023)
          https://github.com/facebookresearch/DiT
        - GaussianFormer-2: Probabilistic Gaussian Superposition for Efficient 3D Occupancy
          https://arxiv.org/abs/2412.04384
    """

    def __init__(self, dim: int, cond_dim: int) -> None:
        super().__init__()
        # elementwise_affine=False：全局 scale/bias 由 cond 动态提供，不学固定参数
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        # 投影到 (scale, shift, gate_logit) × dim，全 zero-init
        # → 训练初期等价于 LayerNorm（恒等映射），梯度稳定
        self.proj = nn.Linear(cond_dim, dim * 3)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(
        self,
        x: torch.Tensor,     # [N, K, dim]
        cond: torch.Tensor,  # [N, cond_dim]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """返回 (调制后的 query, gate)。

        用法：
            x_mod, gate = adaln(x, cond)
            x = x + gate * sublayer(x_mod)   # gated residual

        gate 直接由 zero-init 投影给出，初始恒为 0；
        因此残差支路在训练起点严格关闭，与 DiT 的 identity init 对齐。
        """
        mod = self.proj(cond).unsqueeze(1)          # [N, 1, dim*3]
        scale, shift, gate_logit = mod.chunk(3, dim=-1)  # 各 [N, 1, dim]
        x_mod = self.norm(x) * (1.0 + scale) + shift
        return x_mod, gate_logit
