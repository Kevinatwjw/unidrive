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
from .gaussian_count_predictor import GaussianCountPredictor
from .geo_refiner import GeoRefiner
from .heads import PredictionHeads, SHColorHead, sh_num_coeffs
from .sparse_encoder import SparseEncoderSpconv

try:
    from .sparse_encoder import SparseEncoder
except Exception:
    SparseEncoder = None

from .transformer import BudgetAwareGaussianDecoder, SpatialCrossAttention
from .image_encoder import RGBEncoder, Projector
from .sky import SkyBackgroundModel

__all__ = [
    "GeoRefiner",
    "SparseEncoder",
    "SparseEncoderSpconv",
    "BEVFeatureEncoder",
    "BudgetAwareGaussianDecoder",
    "SpatialCrossAttention",
    "PredictionHeads",
    "SHColorHead",
    "sh_num_coeffs",
    "GaussianAdapter",
    "GaussianCountPredictor",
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
    "Projector",
    "SkyBackgroundModel",
]
