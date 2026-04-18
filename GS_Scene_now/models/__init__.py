"""神经网络定义层模块 (Learnable)。

包含所有可学习的神经网络模型。
"""

from .bev_encoder import BEVFeatureEncoder
from .blocks import (
    BasicBlock2D,
    Bottleneck2D,
    SinusoidalPositionalEncoding,
    SparseResBlockSpconv,
    BasicConvolutionBlockSpconv,
    conv1x1,
    conv3x3,
)

try:
    from .blocks import SparseResBlock, BasicConvolutionBlock
except Exception:
    SparseResBlock = None
    BasicConvolutionBlock = None

from .gaussian_adapter import GaussianAdapter
from .geo_refiner import GeoRefiner
from .heads import PredictionHeads
from .sparse_encoder import SparseEncoderSpconv

try:
    from .sparse_encoder import SparseEncoder
except Exception:
    SparseEncoder = None

from .transformer import (
    VoxelGaussianDecoder,
    BudgetAwareGaussianDecoder,
    SpatialCrossAttention,
)
from .image_encoder import RGBEncoder, ColorHead, MultiFrameColorInjector, Projector
from .sparse_color_propagation import SparseColorPropagation
from .sky import SkyBackgroundModel

__all__ = [
    "GeoRefiner",
    "SparseEncoder",
    "SparseEncoderSpconv",
    "BEVFeatureEncoder",
    "VoxelGaussianDecoder",
    "BudgetAwareGaussianDecoder",
    "SpatialCrossAttention",
    "PredictionHeads",
    "GaussianAdapter",
    "SparseResBlock",
    "SparseResBlockSpconv",
    "BasicConvolutionBlock",
    "BasicConvolutionBlockSpconv",
    "BasicBlock2D",
    "Bottleneck2D",
    "SinusoidalPositionalEncoding",
    "conv1x1",
    "conv3x3",
    "RGBEncoder",
    "ColorHead",
    "MultiFrameColorInjector",
    "Projector",
    "SparseColorPropagation",
    "SkyBackgroundModel",
]
