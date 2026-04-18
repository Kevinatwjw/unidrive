"""Gaussian splatting renderer using gsplat library.

This module provides rendering functions for 3D Gaussian splatting using
the gsplat library's rasterization backend.
"""

import torch
import warnings
from typing import Optional, Tuple

from gsplat.rendering import rasterization

from .render_utils import apply_depth_colormap, apply_semantic_colormap


def _prepare_colors_and_sh_degree(
    *,
    n: int,
    device: torch.device,
    pts_rgb: Optional[torch.Tensor],
    shs: Optional[torch.Tensor],
    expected_sh_degree: int = 3,
) -> Tuple[torch.Tensor, Optional[int]]:
    """Prepare `colors` and `sh_degree` for gsplat rasterization.

    Args:
        n: Number of Gaussians (N).
        device: Target device for returned tensors.
        pts_rgb: Precomputed RGB colors with shape (N, 3) if SH is absent.
        shs: SH coefficients with shape (N, K, 3). If provided and non-empty,
            we use SH and set `sh_degree` to `expected_sh_degree`.
        expected_sh_degree: Expected SH degree (project convention).

    Returns:
        A tuple of (`colors`, `sh_degree`). `sh_degree` is `None` when using RGB.

    Raises:
        ValueError: If shapes are inconsistent or required inputs are missing.
        TypeError: If provided inputs are not tensors when expected.
    """
    expected_k = (expected_sh_degree + 1) ** 2

    if shs is not None:
        if not torch.is_tensor(shs):
            raise TypeError(f"shs must be a torch.Tensor, got {type(shs)}")
        if shs.numel() > 0:
            colors = shs.to(device=device, dtype=torch.float32).contiguous()
            if colors.dim() != 3 or colors.shape[-1] != 3:
                raise ValueError(
                    f"shs must be (N, K, 3), got {tuple(colors.shape)}"
                )
            if int(colors.shape[0]) != n:
                raise ValueError(
                    f"shs N mismatch: shs={int(colors.shape[0])}, N={n}"
                )

            k = int(colors.shape[1])
            if k < expected_k:
                raise ValueError(
                    f"SH bases mismatch: got K={k}, expected K={expected_k} "
                    f"for degree={expected_sh_degree}. Upstream SH output is too small."
                )
            if k > expected_k:
                warnings.warn(
                    f"SH bases mismatch: got K={k}, expected K={expected_k} "
                    f"for degree={expected_sh_degree}. Slicing to K={expected_k}.",
                    stacklevel=2,
                )
                colors = colors[:, :expected_k, :].contiguous()

            return colors, expected_sh_degree

    if pts_rgb is None:
        raise ValueError("pts_rgb is required when shs is None/empty.")
    if not torch.is_tensor(pts_rgb):
        raise TypeError(f"pts_rgb must be a torch.Tensor, got {type(pts_rgb)}")

    colors = pts_rgb.to(device=device, dtype=torch.float32).contiguous()
    if colors.dim() != 2 or colors.shape[1] != 3:
        raise ValueError(f"pts_rgb must be (N, 3), got {tuple(colors.shape)}")
    if int(colors.shape[0]) != n:
        raise ValueError(f"pts_rgb N mismatch: rgb={int(colors.shape[0])}, N={n}")
    return colors, None


def render(
    K: torch.Tensor,
    w2c: torch.Tensor,
    height: int,
    width: int,
    pts_xyz: torch.Tensor,
    pts_rgb: Optional[torch.Tensor],
    rotations: torch.Tensor,
    scales: torch.Tensor,
    opacity: torch.Tensor,
    shs: Optional[torch.Tensor],
    bg_color: torch.Tensor,
) -> dict:
    """Render RGB/depth/alpha using gsplat rasterization.

    Coordinate convention:
    - `pts_xyz` are **world/global** coordinates.
    - `w2c` is **world->camera** transform matrix.
    - `K` is the intrinsic matrix.

    Args:
        K: Camera intrinsic matrix [3, 3].
        w2c: World-to-Camera transform matrix [4, 4].
        height: Image height.
        width: Image width.
        pts_xyz: Gaussian centers in world coordinates [N, 3].
        pts_rgb: Precomputed RGB colors [N, 3], required if shs is None.
        rotations: Quaternion rotations (wxyz) [N, 4].
        scales: Gaussian scales [N, 3].
        opacity: Opacity values [N, 1].
        shs: Spherical harmonics coefficients [N, K, 3], K=16 for degree=3.
        bg_color: Background color [3].

    Returns:
        dict with keys:
            - render_color: RGB image [H, W, 3]
            - depth: Depth map [H, W, 1]
            - alpha: Alpha channel [H, W, 1]
            - radii: Screen-space radii [N] or None
    """
    device = pts_xyz.device
    height = int(height)
    width = int(width)
    alpha_bg_thresh = 0.10
    max_depth = 51.2

    # 处理背景颜色
    if not torch.is_tensor(bg_color):
        bg_color = torch.tensor(bg_color, dtype=torch.float32, device=device)
    bg_color = bg_color.to(device=device, dtype=torch.float32).view(3)

    # 输入验证
    if K.shape != (3, 3):
        raise ValueError(f"K must be (3, 3), got {tuple(K.shape)}")
    if w2c.shape != (4, 4):
        raise ValueError(f"w2c must be (4, 4), got {tuple(w2c.shape)}")
    if pts_xyz.dim() != 2 or pts_xyz.shape[1] != 3:
        raise ValueError(f"pts_xyz must be (N, 3), got {tuple(pts_xyz.shape)}")
    if rotations.dim() != 2 or rotations.shape[1] != 4:
        raise ValueError(f"rotations must be (N, 4), got {tuple(rotations.shape)}")
    if scales.dim() != 2 or scales.shape[1] != 3:
        raise ValueError(f"scales must be (N, 3), got {tuple(scales.shape)}")

    n = int(pts_xyz.shape[0])
    if rotations.shape[0] != n:
        raise ValueError(
            f"N mismatch: pts_xyz={n}, rotations={int(rotations.shape[0])}"
        )
    if scales.shape[0] != n:
        raise ValueError(f"N mismatch: pts_xyz={n}, scales={int(scales.shape[0])}")

    # 准备 gsplat 输入数据
    # gsplat 使用 [C, 3, 3] 和 [C, 4, 4] 格式，C=1
    Ks = K.to(device=device, dtype=torch.float32).contiguous().unsqueeze(0)  # [1, 3, 3]
    viewmats = w2c.to(device=device, dtype=torch.float32).contiguous().unsqueeze(0)  # [1, 4, 4]

    means = pts_xyz.to(device=device, dtype=torch.float32).contiguous()
    quats = rotations.to(device=device, dtype=torch.float32).contiguous()
    scales_t = scales.to(device=device, dtype=torch.float32).contiguous()

    opacities = opacity.to(device=device, dtype=torch.float32)
    if opacities.dim() == 2 and opacities.shape[-1] == 1:
        opacities = opacities.squeeze(-1)  # gsplat 需要 [N] 格式
    opacities = opacities.contiguous()
    if opacities.dim() != 1 or opacities.shape[0] != n:
        raise ValueError(
            f"opacity must be (N,) or (N,1). Got {tuple(opacities.shape)}, N={n}"
        )

    # 准备 colors 和 sh_degree
    colors, sh_degree = _prepare_colors_and_sh_degree(
        n=n,
        device=device,
        pts_rgb=pts_rgb,
        shs=shs,
        expected_sh_degree=3,
    )

    # 背景颜色 [C, 3]
    backgrounds = bg_color.view(1, 3)

    # 调用 gsplat rasterization
    # 使用 "RGB+ED" 模式获取期望深度（Expected Depth）
    # ED = D / A，消除半透明物体对深度的影响，正确反映物理位置
    render_colors, render_alphas, meta = rasterization(
        means=means,
        quats=quats,
        scales=scales_t,
        opacities=opacities,
        colors=colors,
        viewmats=viewmats,
        Ks=Ks,
        width=width,
        height=height,
        sh_degree=sh_degree,
        render_mode="RGB+ED",  # Expected Depth，用于几何监督
        packed=False,
        backgrounds=backgrounds,
        rasterize_mode="classic",
    )

    # 输出处理
    # render_colors: [C, H, W, 4] (RGB + ED)
    # render_alphas: [C, H, W, 1]
    rgbed = render_colors[0]  # [H, W, 4]
    alpha = render_alphas[0]  # [H, W, 1]

    rgb = rgbed[..., :3]  # [H, W, 3]
    depth = rgbed[..., 3:4]  # [H, W, 1] - Expected Depth

    # 处理低 alpha 区域的深度（设为最大深度）
    bg_mask = alpha[..., 0] < alpha_bg_thresh  # [H, W]
    if bg_mask.any():
        depth = depth.clone()
        depth[bg_mask] = float(max_depth)

    return {
        "render_color": rgb,
        "depth": depth,
        "radii": meta.get("radii", None),
        "alpha": alpha,
    }


def render_semantic_depth(
    extrinsics: torch.Tensor,
    intrinsics: torch.Tensor,
    image_shape: Tuple[int, int],
    pts_xyz: torch.Tensor,
    pts_rgb: torch.Tensor,
    feat: torch.Tensor,
    rotations: torch.Tensor,
    scales: torch.Tensor,
    opacity: torch.Tensor,
    bg_color: torch.Tensor,
    logger=None,
    log_tag: str = "",
) -> dict:
    """Render RGB, semantic features, and depth using gsplat rasterization.

    Args:
        extrinsics: Camera-to-World (c2w) transform matrix [4, 4].
        intrinsics: Camera intrinsic matrix [3, 3].
        image_shape: Target image size (H, W).
        pts_xyz: Gaussian centers in world coordinates [N, 3].
        pts_rgb: Precomputed RGB colors [N, 3].
        feat: Semantic features [N, F] (e.g., F=20 for one-hot encoding).
        rotations: Quaternion rotations (wxyz) [N, 4].
        scales: Gaussian scales [N, 3].
        opacity: Opacity values [N, 1].
        bg_color: Background color [3], must be on GPU.
        logger: Optional logger for debugging.
        log_tag: Optional tag for log messages.

    Returns:
        dict with keys:
            - render_color: RGB image [3, H, W] (channel-first)
            - render_feat: Semantic feature map [F, H, W] (channel-first)
            - render_depth: Depth map [1, H, W] (channel-first)
            - render_alpha: Alpha channel [1, H, W] (channel-first)
            - radii: Screen-space radii [N] or None
    """
    device = pts_xyz.device
    height, width = image_shape
    alpha_bg_thresh = 0.10
    max_depth = 51.2

    # 处理背景颜色
    if torch.is_tensor(bg_color):
        bg_color = bg_color.to(device=device, dtype=torch.float32)
    else:
        bg_color = torch.tensor(bg_color, dtype=torch.float32, device=device)
    bg_color = bg_color.view(3)

    # c2w -> w2c
    w2c = torch.inverse(extrinsics)

    if logger:
        tag = f"[{log_tag}] " if log_tag else ""
        logger.info(f"{tag}w2c:\n{w2c.detach().cpu()}")
        logger.info(f"{tag}intrinsics:\n{intrinsics.detach().cpu()}")

    # 准备 gsplat 输入数据
    Ks = intrinsics.to(device=device, dtype=torch.float32).contiguous().unsqueeze(0)  # [1, 3, 3]
    viewmats = w2c.to(device=device, dtype=torch.float32).contiguous().unsqueeze(0)  # [1, 4, 4]

    means = pts_xyz.to(device=device, dtype=torch.float32).contiguous()
    quats = rotations.to(device=device, dtype=torch.float32).contiguous()
    scales_t = scales.to(device=device, dtype=torch.float32).contiguous()

    opacities = opacity.to(device=device, dtype=torch.float32)
    if opacities.dim() == 2 and opacities.shape[-1] == 1:
        opacities = opacities.squeeze(-1)  # gsplat 需要 [N] 格式
    opacities = opacities.contiguous()

    # 准备 colors: 拼接 RGB 和语义特征
    colors_rgb = pts_rgb.to(device=device, dtype=torch.float32).contiguous()  # [N, 3]
    colors_feat = feat.to(device=device, dtype=torch.float32).contiguous()  # [N, F]
    feat_dim = colors_feat.shape[1]
    colors = torch.cat([colors_rgb, colors_feat], dim=-1)  # [N, 3+F]

    # 背景颜色: RGB + 语义背景（第一个类别设为 1，其余为 0）
    bg_feat = torch.zeros(feat_dim, device=device, dtype=torch.float32)
    bg_feat[0] = 1.0  # none/background label
    backgrounds = torch.cat([bg_color, bg_feat]).view(1, 3 + feat_dim)  # [1, 3+F]

    # 调用 gsplat rasterization
    # 使用 "RGB+ED" 模式获取期望深度（Expected Depth）
    render_colors, render_alphas, meta = rasterization(
        means=means,
        quats=quats,
        scales=scales_t,
        opacities=opacities,
        colors=colors,
        viewmats=viewmats,
        Ks=Ks,
        width=width,
        height=height,
        sh_degree=None,  # 不使用 SH，使用预计算颜色
        render_mode="RGB+ED",  # Expected Depth，用于几何监督
        packed=False,
        backgrounds=backgrounds,
        rasterize_mode="classic",
    )

    # 输出处理
    # render_colors: [C, H, W, 3+F+1] (RGB + feat + ED)
    # render_alphas: [C, H, W, 1]
    rendered = render_colors[0]  # [H, W, 3+F+1]
    alpha = render_alphas[0]  # [H, W, 1]

    rgb = rendered[..., :3]  # [H, W, 3]
    semantic = rendered[..., 3:3 + feat_dim]  # [H, W, F]
    depth = rendered[..., 3 + feat_dim:3 + feat_dim + 1]  # [H, W, 1]

    # 处理低 alpha 区域
    none_mask = alpha[..., 0] < alpha_bg_thresh  # [H, W]
    if none_mask.any():
        none_label = torch.zeros(feat_dim, device=device, dtype=torch.float32)
        none_label[0] = 1.0
        semantic = semantic.clone()
        semantic[none_mask] = none_label
        depth = depth.clone()
        depth[none_mask] = float(max_depth)

    # 转换为 channel-first 格式以匹配原 diff_gaussian_rasterization 输出
    # [H, W, C] -> [C, H, W]
    rgb = rgb.permute(2, 0, 1).contiguous()        # [3, H, W]
    semantic = semantic.permute(2, 0, 1).contiguous()  # [F, H, W]
    depth = depth.permute(2, 0, 1).contiguous()    # [1, H, W]
    alpha = alpha.permute(2, 0, 1).contiguous()    # [1, H, W]

    return {
        "render_color": rgb,
        "render_feat": semantic,
        "render_depth": depth,
        "render_alpha": alpha,
        "radii": meta.get("radii", None),
    }
