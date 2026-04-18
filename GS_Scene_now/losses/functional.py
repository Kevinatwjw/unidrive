"""无状态数学算子。

[Functional] 提供核心的可微分数学运算，供其他损失模块调用。
本模块不包含任何 nn.Module 类，仅包含纯函数。

参考实现：
- SSIM: gaussian-splatting/utils/loss_utils.py
- Focal Loss: SUGOcc/maskdino/models/criterion.py
- Lovasz: SUGOcc/sugocc/utils/lovasz_softmax.py
"""

from __future__ import annotations

from math import exp
from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.autograd import Variable


# ============================================================================
# Depth → Normal（反投影 + 叉积）
# ============================================================================
#
# 参考实现：
# - Kornia:      kornia.geometry.depth.depth_to_normals
# - GaussianOcc: lib/gaussian_renderer/point_utils.py  depth_to_normal
# - MegaSaM:     cvd_opt/geometry_utils.py  NormalGenerator
#
# 正确做法：depth → K^{-1} 反投影 3D 点云 → 空间梯度 → 叉积 → 归一化


def _depth_to_3d(
    depth: Tensor,
    intrinsics: Tensor,
) -> Tensor:
    """将深度图反投影到相机坐标系下的 3D 点云。

    Args:
        depth: [B, 1, H, W]  每像素深度值（米）。
        intrinsics: [B, 3, 3]  相机内参。

    Returns:
        [B, 3, H, W]  相机坐标系下 3D 点 (X, Y, Z)。
    """
    B, _, H, W = depth.shape
    device = depth.device
    dtype = depth.dtype

    fx = intrinsics[:, 0, 0]  # [B]
    fy = intrinsics[:, 1, 1]
    cx = intrinsics[:, 0, 2]
    cy = intrinsics[:, 1, 2]

    u = torch.arange(W, device=device, dtype=dtype)
    v = torch.arange(H, device=device, dtype=dtype)
    grid_v, grid_u = torch.meshgrid(v, u, indexing="ij")  # [H, W]
    grid_u = grid_u.unsqueeze(0).expand(B, -1, -1)  # [B, H, W]
    grid_v = grid_v.unsqueeze(0).expand(B, -1, -1)

    z = depth.squeeze(1)  # [B, H, W]
    x = (grid_u - cx.view(B, 1, 1)) * z / fx.view(B, 1, 1)
    y = (grid_v - cy.view(B, 1, 1)) * z / fy.view(B, 1, 1)

    return torch.stack([x, y, z], dim=1)  # [B, 3, H, W]


def depth_to_normal(
    depth: Tensor,
    intrinsics: Tensor,
) -> Tensor:
    """从深度图计算表面法向量（反投影 3D + 有限差分叉积）。

    算法（与 Kornia / GaussianOcc / MegaSaM 一致）：
      1. 用 K^{-1} 将深度图反投影到 3D 点云 P(u,v)
      2. 中心差分计算切向量 t_u, t_v
      3. n = t_u × t_v，归一化到单位长度

    Args:
        depth: 深度图 [B, 1, H, W]。
        intrinsics: 相机内参矩阵 [B, 3, 3]。

    Returns:
        法向量图 [B, 3, H, W]，归一化到单位长度。
        边界像素 (1px) 的法线为零向量归一化后的结果。
    """
    pts = _depth_to_3d(depth, intrinsics)  # [B, 3, H, W]

    # 中心差分（stride=2 有限差分）
    # dv = P[row+1, col] - P[row-1, col]  (沿 v / 行方向)
    # du = P[row, col+1] - P[row, col-1]  (沿 u / 列方向)
    dv = pts[:, :, 2:, 1:-1] - pts[:, :, :-2, 1:-1]  # [B, 3, H-2, W-2]
    du = pts[:, :, 1:-1, 2:] - pts[:, :, 1:-1, :-2]  # [B, 3, H-2, W-2]

    # cross(du, dv) 使得正对相机的平面法线 nz > 0，
    # 与 Omnidata / Metric3D 等 GT 法线估计模型的约定一致。
    normal_inner = torch.cross(du, dv, dim=1)  # [B, 3, H-2, W-2]
    normal_inner = F.normalize(normal_inner, p=2, dim=1)

    # 填充边界（置零后归一化 → 保持 shape 一致）
    B, _, H, W = depth.shape
    normals = torch.zeros(B, 3, H, W, device=depth.device, dtype=depth.dtype)
    normals[:, :, 1:-1, 1:-1] = normal_inner.to(dtype=normals.dtype)

    return normals


def align_depth_least_square(
    pred: Tensor,
    target: Tensor,
    mask: Tensor,
) -> Tensor:
    """使用最小二乘法对齐预测深度到目标深度。

    求解 s, t 使得 || s * pred + t - target ||^2 最小化。

    Args:
        pred: 预测深度图 [B, 1, H, W] 或 [B, H, W]。
        target: 目标深度图 [B, 1, H, W] 或 [B, H, W]。
        mask: 有效像素掩码 [B, 1, H, W] 或 [B, H, W]，True 表示有效。

    Returns:
        对齐后的预测深度 [B, 1, H, W] 或 [B, H, W]。

    Raises:
        RuntimeError: 当最小二乘求解失败时抛出异常。
    """
    original_shape = pred.shape
    if pred.dim() == 4:
        B = pred.shape[0]
        pred_flat = pred.view(B, -1)
        target_flat = target.view(B, -1)
        mask_flat = mask.view(B, -1)
    else:
        B = pred.shape[0]
        pred_flat = pred.view(B, -1)
        target_flat = target.view(B, -1)
        mask_flat = mask.view(B, -1)

    aligned_pred = pred.clone()

    for b in range(B):
        valid_mask = mask_flat[b].bool()
        n_valid = valid_mask.sum().item()

        # 如果没有有效像素，直接报错
        if n_valid == 0:
            raise ValueError(f"Batch {b}: No valid pixels for depth alignment")

        pred_valid = pred_flat[b, valid_mask].float()
        target_valid = target_flat[b, valid_mask].float()

        # 构建最小二乘问题: [pred, 1] @ [s, t]^T = target
        A = torch.stack([pred_valid, torch.ones_like(pred_valid)], dim=1)
        y = target_valid.unsqueeze(1)

        # 求解 - 不使用 try-except，让错误直接暴露
        result = torch.linalg.lstsq(A, y)
        s = result.solution[0, 0]
        t = result.solution[1, 0]

        # 检查解的有效性
        if not torch.isfinite(s) or not torch.isfinite(t):
            raise ValueError(f"Batch {b}: lstsq returned non-finite values: s={s}, t={t}")

        if s <= 0:
            raise ValueError(f"Batch {b}: Scale factor s={s} <= 0, depth alignment failed")

        # 应用对齐
        aligned_value = (s * pred[b].float() + t).to(dtype=aligned_pred.dtype)
        aligned_pred[b] = aligned_value

    return aligned_pred.view(original_shape)


# ============================================================================
# Focal Loss（参考 MaskDINO/RetinaNet 实现）
# ============================================================================


def sigmoid_focal_loss(
    inputs: Tensor,
    targets: Tensor,
    alpha: float = 0.25,
    gamma: float = 2.0,
) -> Tensor:
    """Sigmoid Focal Loss（用于二分类/多标签）。

    参考: RetinaNet (https://arxiv.org/abs/1708.02002)

    Args:
        inputs: 预测 logits [N, C]。
        targets: 目标（one-hot 或 soft labels）[N, C]。
        alpha: 正样本权重。
        gamma: 聚焦参数。

    Returns:
        Focal Loss 值。
    """
    prob = inputs.sigmoid()
    ce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    p_t = prob * targets + (1 - prob) * (1 - targets)
    loss = ce_loss * ((1 - p_t) ** gamma)

    if alpha >= 0:
        alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
        loss = alpha_t * loss

    return loss.mean()


def focal_loss(
    inputs: Tensor,
    targets: Tensor,
    alpha: float = 0.25,
    gamma: float = 2.0,
    ignore_index: int = -1,
    reduction: str = "mean",
) -> Tensor:
    """多类别 Focal Loss（Softmax 版本）。

    Args:
        inputs: 预测 logits [N, C] 或 [B, C, H, W]。
        targets: 目标类别索引 [N] 或 [B, H, W]。
        alpha: 正样本权重。
        gamma: 聚焦参数。
        ignore_index: 忽略的类别索引。
        reduction: 归约方式。

    Returns:
        Focal Loss 值。
    """
    if inputs.dim() == 4:
        B, C, H, W = inputs.shape
        inputs = inputs.permute(0, 2, 3, 1).reshape(-1, C)
        targets = targets.view(-1)

    # 过滤无效样本
    valid_mask = targets != ignore_index
    if not valid_mask.any():
        return inputs.new_tensor(0.0)

    inputs_valid = inputs[valid_mask]
    targets_valid = targets[valid_mask]

    # 计算 CE loss
    ce_loss = F.cross_entropy(inputs_valid, targets_valid, reduction="none")

    # 计算 focal weight
    p = F.softmax(inputs_valid, dim=1)
    p_t = p.gather(1, targets_valid.unsqueeze(1)).squeeze(1)
    focal_weight = alpha * (1 - p_t).pow(gamma)

    loss = focal_weight * ce_loss

    if reduction == "mean":
        return loss.mean()
    elif reduction == "sum":
        return loss.sum()
    return loss


# ============================================================================
# SSIM（参考 gaussian-splatting 官方实现）
# ============================================================================


def _gaussian(window_size: int, sigma: float) -> Tensor:
    """创建 1D 高斯核。"""
    gauss = torch.tensor([
        exp(-(x - window_size // 2) ** 2 / (2 * sigma ** 2))
        for x in range(window_size)
    ])
    return gauss / gauss.sum()


def _create_window(window_size: int, channel: int) -> Tensor:
    """创建 2D 高斯窗口。"""
    _1D_window = _gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = Variable(_2D_window.expand(channel, 1, window_size, window_size).contiguous())
    return window


def ssim(
    img1: Tensor,
    img2: Tensor,
    window_size: int = 11,
    size_average: bool = True,
) -> Tensor:
    """计算 SSIM（参考 gaussian-splatting 官方实现）。

    Args:
        img1: 图像1 [B, C, H, W]。
        img2: 图像2 [B, C, H, W]。
        window_size: 高斯窗口大小。
        size_average: 是否取平均。

    Returns:
        SSIM 值。
    """
    channel = img1.size(-3)
    window = _create_window(window_size, channel)

    if img1.is_cuda:
        window = window.cuda(img1.get_device())
    window = window.type_as(img1)

    return _ssim(img1, img2, window, window_size, channel, size_average)


def _ssim_compute_map(
    img1: Tensor,
    img2: Tensor,
    window: Tensor,
    window_size: int,
    channel: int,
) -> Tensor:
    """计算像素级 SSIM map，返回 [B, C, H, W]。不做任何 reduce。"""
    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    return ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / (
        (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
    )


def _ssim(
    img1: Tensor,
    img2: Tensor,
    window: Tensor,
    window_size: int,
    channel: int,
    size_average: bool = True,
) -> Tensor:
    """SSIM 内部实现。"""
    ssim_map = _ssim_compute_map(img1, img2, window, window_size, channel)

    if size_average:
        return ssim_map.mean()
    else:
        return ssim_map.mean(1).mean(1).mean(1)


def masked_ssim(
    img1: Tensor,
    img2: Tensor,
    mask: Optional[Tensor] = None,
    window_size: int = 11,
) -> Tensor:
    """带 valid_mask 的 SSIM，仅在有效像素上平均。

    Args:
        img1: [B, C, H, W]
        img2: [B, C, H, W]
        mask: [B, 1, H, W] 有效区域（非天空）掩码，float 或 bool。
              None 表示全图有效，等价于原始 ssim。
        window_size: 高斯窗口大小。

    Returns:
        标量 SSIM 值（仅统计有效像素）。
    """
    channel = img1.size(-3)
    window = _create_window(window_size, channel)
    if img1.is_cuda:
        window = window.cuda(img1.get_device())
    window = window.type_as(img1)

    ssim_map = _ssim_compute_map(img1, img2, window, window_size, channel)  # [B, C, H, W]

    if mask is not None:
        mask_f = mask.float()
        if mask_f.dim() == 3:
            mask_f = mask_f.unsqueeze(1)
        mask_expand = mask_f.expand_as(ssim_map)
        n_valid = mask_expand.sum().clamp(min=1.0)
        return (ssim_map * mask_expand).sum() / n_valid
    return ssim_map.mean()


# ============================================================================
# Lovasz Softmax Loss（参考 SUGOcc 实现）
# ============================================================================


def _lovasz_grad(gt_sorted: Tensor) -> Tensor:
    """计算 Lovasz 扩展的梯度。"""
    p = len(gt_sorted)
    gts = gt_sorted.sum()
    intersection = gts - gt_sorted.float().cumsum(0)
    union = gts + (1 - gt_sorted).float().cumsum(0)
    jaccard = 1.0 - intersection / union
    if p > 1:
        jaccard[1:p] = jaccard[1:p] - jaccard[0:-1]
    return jaccard


def _flatten_probas(
    probas: Tensor,
    labels: Tensor,
    ignore: Optional[int] = None,
) -> tuple[Tensor, Tensor]:
    """展平概率和标签。"""
    if probas.dim() == 3:
        B, H, W = probas.size()
        probas = probas.view(B, 1, H, W)

    B, C, H, W = probas.size()
    probas = probas.permute(0, 2, 3, 1).contiguous().view(-1, C)
    labels = labels.view(-1)

    if ignore is None:
        return probas, labels

    valid = labels != ignore
    vprobas = probas[valid]
    vlabels = labels[valid]
    return vprobas, vlabels


def lovasz_softmax(
    probas: Tensor,
    labels: Tensor,
    classes: str = "present",
    ignore: Optional[int] = None,
) -> Tensor:
    """Multi-class Lovasz-Softmax loss。

    Args:
        probas: 类别概率 [B, C, H, W]。
        labels: 标签 [B, H, W]。
        classes: 'all', 'present', 或类别列表。
        ignore: 忽略的标签值。

    Returns:
        Lovasz softmax loss。
    """
    vprobas, vlabels = _flatten_probas(probas, labels, ignore)

    if vprobas.numel() == 0:
        return vprobas.new_tensor(0.0)

    C = vprobas.size(1)
    losses = []
    class_to_sum = list(range(C)) if classes in ["all", "present"] else classes

    for c in class_to_sum:
        fg = (vlabels == c).float()
        if classes == "present" and fg.sum() == 0:
            continue
        class_pred = vprobas[:, c]
        errors = (fg - class_pred).abs()
        errors_sorted, perm = torch.sort(errors, 0, descending=True)
        fg_sorted = fg[perm.data]
        losses.append(torch.dot(errors_sorted, _lovasz_grad(fg_sorted)))

    if len(losses) == 0:
        return vprobas.new_tensor(0.0)

    return sum(losses) / len(losses)


# ============================================================================
# 其他辅助函数
# ============================================================================


def binary_entropy(prob: Tensor) -> Tensor:
    """计算二元熵。

    H(p) = -(p * log(p) + (1-p) * log(1-p))
    """
    p = torch.clamp(prob, 1e-7, 1.0 - 1e-7)
    return -(p * torch.log(p) + (1 - p) * torch.log(1 - p))


def cosine_similarity_loss(
    pred: Tensor,
    target: Tensor,
    mask: Optional[Tensor] = None,
    dim: int = 1,
) -> Tensor:
    """余弦相似度损失: 1 - cos_sim(pred, target)。"""
    pred_norm = F.normalize(pred, p=2, dim=dim)
    target_norm = F.normalize(target, p=2, dim=dim)
    cos_sim = (pred_norm * target_norm).sum(dim=dim)
    loss = 1.0 - cos_sim

    if mask is not None:
        if mask.dim() == 4:
            mask = mask.squeeze(1)
        loss = loss * mask.float()
        n_valid = mask.sum()
        if n_valid == 0:
            raise ValueError("No valid pixels for cosine similarity loss")
        return loss.sum() / n_valid

    return loss.mean()


def smooth_l1_loss_with_mask(
    pred: Tensor,
    target: Tensor,
    mask: Tensor,
    beta: float = 1.0,
) -> Tensor:
    """带掩码的 Smooth L1 损失。"""
    diff = torch.abs(pred - target)
    cond = diff < beta
    loss = torch.where(cond, 0.5 * diff ** 2 / beta, diff - 0.5 * beta)

    mask_float = mask.float()
    loss = loss * mask_float
    n_valid = mask_float.sum()

    if n_valid == 0:
        raise ValueError("No valid pixels for smooth L1 loss")

    return loss.sum() / n_valid


# ============================================================================
# Dice Loss（参考 MaskDINO 实现）
# ============================================================================


def dice_loss(
    inputs: Tensor,
    targets: Tensor,
) -> Tensor:
    """Dice loss，类似于 mask 的 IoU。

    Args:
        inputs: 预测 logits [N, H*W]。
        targets: 目标 [N, H*W]。

    Returns:
        Dice loss。
    """
    inputs = inputs.sigmoid()
    inputs = inputs.flatten(1)
    numerator = 2 * (inputs * targets).sum(-1)
    denominator = inputs.sum(-1) + targets.sum(-1)
    loss = 1 - (numerator + 1) / (denominator + 1)
    return loss.mean()
