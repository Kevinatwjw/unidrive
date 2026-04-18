"""BEV 编码器。

[Condition] 2D BEV Encoder (Iso-ResNet, Stride=1)
等分辨率 ResNet，用于编码 BEV 特征图（保持分辨率不变，200x200 -> 200x200）。
"""

from typing import Callable, List, Optional, Type, Union
import torch
import torch.nn as nn
from torch import Tensor
from .blocks import BasicBlock2D, Bottleneck2D, conv1x1


class BEVFeatureEncoder(nn.Module):
    """BEV 特征编码器（等分辨率 ResNet）。

    基于 ResNet BasicBlock 的等分辨率编码器 (Iso-ResNet)。
    输入: [B, 18, 200, 200]
    输出: [B, 32, 200, 200] (分辨率不变!)

    关键设计：
    - 所有 stride=1，保持 200x200 分辨率
    - 使用 BasicBlock2D 构建残差层
    - 与体素网格对齐（200x200 对应 200x200 体素）
    """

    def __init__(
        self,
        in_channels: int = 18,
        out_channels: int = 32,
        layers: List[int] = [2, 2],
        block: Type[Union[BasicBlock2D, Bottleneck2D]] = BasicBlock2D,
        zero_init_residual: bool = False,
        groups: int = 1,
        width_per_group: int = 64,
        norm_layer: Optional[Callable[..., nn.Module]] = None,
    ) -> None:
        """初始化 BEV 特征编码器。

        Args:
            in_channels: 输入通道数（BEV 语义图通道数，例如 18）。
            out_channels: 输出通道数，默认 32。
            layers: 每层的残差块数量，默认 [2, 2]（类似 ResNet18 的前两层）。
            block: 残差块类型，默认 BasicBlock2D。
            zero_init_residual: 是否零初始化残差分支的最后一个 BN。
            groups: 分组卷积组数。
            width_per_group: 每组的基础宽度。
            norm_layer: 归一化层（默认 BatchNorm2d）。
        """
        super().__init__()

        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        self._norm_layer = norm_layer

        self.inplanes = 32  # 初始通道数
        self.dilation = 1
        self.groups = groups
        self.base_width = width_per_group

        # 1. Stem（不降采样，stride=1）
        # 原代码: stride=2 -> 改为 stride=1 以保持分辨率
        self.conv1 = nn.Conv2d(
            in_channels, self.inplanes, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn1 = norm_layer(self.inplanes)
        self.relu = nn.ReLU(inplace=True)

        # 2. ResLayers（保持分辨率，stride=1）
        # 使用 _make_layer 逻辑，但强制 stride=1
        self.layer1 = self._make_layer(block, 32, layers[0], stride=1)
        self.layer2 = self._make_layer(block, out_channels, layers[1], stride=1)

        # 权重初始化
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        # Zero-initialize the last BN in each residual branch
        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, Bottleneck2D):
                    nn.init.constant_(m.bn3.weight, 0)  # type: ignore[arg-type]
                elif isinstance(m, BasicBlock2D):
                    nn.init.constant_(m.bn2.weight, 0)  # type: ignore[arg-type]

    def _make_layer(
        self,
        block: Type[Union[BasicBlock2D, Bottleneck2D]],
        planes: int,
        blocks: int,
        stride: int = 1,
        dilate: bool = False,
    ) -> nn.Sequential:
        """构建残差层。

        Args:
            block: 残差块类型。
            planes: 输出通道数。
            blocks: 残差块数量。
            stride: 步长（强制为 1，保持分辨率）。
            dilate: 是否使用膨胀卷积（未使用）。

        Returns:
            残差层序列。
        """
        norm_layer = self._norm_layer
        downsample = None
        previous_dilation = self.dilation

        if dilate:
            self.dilation *= stride
            stride = 1

        # 核心修改：如果 stride=1 且 in != out，downsample 是 1x1 conv
        # 这允许通道数变化，但保持分辨率不变
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                conv1x1(self.inplanes, planes * block.expansion, stride),
                norm_layer(planes * block.expansion),
            )

        layers = []
        layers.append(
            block(
                self.inplanes,
                planes,
                stride,
                downsample,
                self.groups,
                self.base_width,
                previous_dilation,
                norm_layer,
            )
        )
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(
                block(
                    self.inplanes,
                    planes,
                    groups=self.groups,
                    base_width=self.base_width,
                    dilation=self.dilation,
                    norm_layer=norm_layer,
                )
            )

        return nn.Sequential(*layers)

    def forward(self, bev_map: Tensor) -> Tensor:
        """前向传播。

        Args:
            bev_map: BEV 语义图 [B, C_in, H, W]，例如 [B, 18, 200, 200]。

        Returns:
            编码后的 BEV 特征 [B, C_out, H, W]，例如 [B, 32, 200, 200]（分辨率不变）。
        """
        x = self.conv1(bev_map)  # [B, 32, 200, 200] (stride=1)
        x = self.bn1(x)
        x = self.relu(x)

        x = self.layer1(x)  # [B, 32, 200, 200] (stride=1)
        x = self.layer2(x)  # [B, 32, 200, 200] (stride=1)

        return x
