"""
损失函数模块 (Loss Module)

导出 Feed-Forward 3DGS 训练所需的损失函数类。
"""
from .multi_cam_loss import MultiCamLoss

__all__ = ['MultiCamLoss']
