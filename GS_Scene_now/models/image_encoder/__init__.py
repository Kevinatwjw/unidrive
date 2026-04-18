"""首帧多视角 RGB 编码与颜色注入模块。

包含：
- RGBEncoder: 基于 DINOv2 + Alternating Attention 的图像编码器
- ColorHead: 多源融合颜色预测头
- DenseColorDecoder: image-aligned dense RGB 解码器（单层 / DPT 多层模式）
- DPTTokenFusion: DGGT 风格多层 ViT token 融合
- MultiFrameColorInjector: 首帧 RGB 到多帧体素的颜色注入器
- Projector: 3D→2D 投影采样（来自 DGGT）
"""

from .rgb_encoder import RGBEncoder
from .color_head import ColorHead
from .dense_color_decoder import DenseColorDecoder
from .dpt_fusion import DPTTokenFusion
from .color_injector import MultiFrameColorInjector
from .projector import Projector

__all__ = [
    "RGBEncoder",
    "ColorHead",
    "DenseColorDecoder",
    "DPTTokenFusion",
    "MultiFrameColorInjector",
    "Projector",
]
