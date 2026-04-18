"""Occ2Gaussian modular loss system.

Usage:
    >>> from losses import Occ2GaussianCriterion, LossConfig
    >>> criterion = Occ2GaussianCriterion(LossConfig(render_rgb_l1=1.0))
"""

from .bundle import LossBundle
from .criterion import LossConfig, Occ2GaussianCriterion, build_criterion, ramp_attr_names

__all__ = [
    "LossBundle",
    "LossConfig",
    "Occ2GaussianCriterion",
    "build_criterion",
    "ramp_attr_names",
]
