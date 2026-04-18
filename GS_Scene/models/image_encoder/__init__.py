"""首帧多视角 RGB 编码与场景 token 压缩模块。

包含：
- RGBEncoder: 基于 DINOv2 + Alternating Attention 的图像编码器
- Projector: 3D→2D 投影采样（来自 DGGT）
- SceneTokenCompressor: Perceiver resampler 风格的场景 token 压缩
"""

from .rgb_encoder import RGBEncoder
from .projector import Projector
from .scene_token_compressor import SceneTokenCompressor

__all__ = [
    "RGBEncoder",
    "Projector",
    "SceneTokenCompressor",
]
