"""Occ2Gaussian 模块化损失函数系统。

参考实现：
- gaussian-splatting/utils/loss_utils.py (SSIM, L1)
- GaussianOcc/utils/losses/ (Focal Loss)
- SUGOcc/sugocc/utils/lovasz_softmax.py (Lovasz Softmax)
- SUGOcc/maskdino/models/criterion.py (SetCriterion, Dice Loss)

Usage:
    >>> from GS_Scene.losses import Occ2GaussianCriterion, LossConfig
    >>> config = LossConfig(rgb_l1_ratio=1.0, render_semantic_2d_ratio=0.5)
    >>> criterion = Occ2GaussianCriterion(config)
    >>> struct_bundle = criterion.compute_struct_losses(pred_struct, batch_struct)
    >>> render_bundle = criterion.compute_render_losses(pred_render, batch_render)
"""

from .bundle import LossBundle
from .criterion import LossConfig, Occ2GaussianCriterion, build_criterion
from .functional import (
    align_depth_least_square,
    binary_entropy,
    cosine_similarity_loss,
    depth_to_normal,
    dice_loss,
    focal_loss,
    lovasz_softmax,
    sigmoid_focal_loss,
    smooth_l1_loss_with_mask,
    ssim,
)
from .geometric_loss import DepthSmoothLoss, GeometricConsistencyLoss, SILogLoss
from .angular_normal_loss import AngularL1NormalLoss
from .warp_loss import DepthWarpPhotometricLoss, SSIM as WarpSSIM
from .warp_utils import BackprojectDepth, Project3D
from .regularization_loss import (
    DistortionLoss,
    FlatSurfaceRegularizationLoss,
    GeometryPriorLoss,
    OpacityStabilizationLoss,
    OpacityEntropyLoss,
    PositionRegularizationLoss,
    SparsityRegularizationLoss,
)
from .rgb_loss import PerceptualLoss, RGBReconstructionLoss
from .probabilistic_occ_loss import ProbabilisticOccupancyLoss, SemanticQuotaLoss
from .semantic_loss import SemanticCELoss, SemanticConsistencyLoss

__all__ = [
    # 顶层管理器
    "LossBundle",
    "Occ2GaussianCriterion",
    "LossConfig",
    "build_criterion",
    # 子损失模块
    "RGBReconstructionLoss",
    "ProbabilisticOccupancyLoss",
    "SemanticQuotaLoss",
    "SemanticConsistencyLoss",
    "GeometricConsistencyLoss",
    "GeometryPriorLoss",
    "FlatSurfaceRegularizationLoss",
    "OpacityStabilizationLoss",
    "SparsityRegularizationLoss",
    # 新增模块
    "AngularL1NormalLoss",
    "DepthWarpPhotometricLoss",
    "WarpSSIM",
    "BackprojectDepth",
    "Project3D",
    # 扩展模块
    "PerceptualLoss",
    "SemanticCELoss",
    "DepthSmoothLoss",
    "SILogLoss",
    "OpacityEntropyLoss",
    "DistortionLoss",
    "PositionRegularizationLoss",
    # 函数式接口
    "depth_to_normal",
    "align_depth_least_square",
    "focal_loss",
    "sigmoid_focal_loss",
    "ssim",
    "binary_entropy",
    "cosine_similarity_loss",
    "smooth_l1_loss_with_mask",
    "lovasz_softmax",
    "dice_loss",
]
