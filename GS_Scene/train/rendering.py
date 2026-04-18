"""3D Gaussian rendering helpers.

物理维度约定：
- 所有 Gaussian 张量：`(N, ...)`，其中 N = 场景内剪枝后高斯数
- 渲染输出：`(H, W, C)` → 统一 `rearrange("h w c -> c h w")`
- SH 颜色：`(N, (D+1)^2, 3)`，D 为 sh_degree
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from einops import rearrange
from gsplat.rendering import rasterization
from torch import Tensor

from utils.rotation import quaternion_to_rotation_matrix


def _hwc_to_chw(image: Tensor) -> Tensor:
    """`(H, W, C) -> (C, H, W)` with contiguous memory."""
    return rearrange(image, "h w c -> c h w").contiguous()


def _render_gaussian_channels(
    *,
    gs_dict: dict[str, Tensor],
    opacities: Tensor,
    colors: Tensor,
    viewmat: Tensor,
    K: Tensor,
    image_hw: tuple[int, int],
    backgrounds: Tensor,
    sh_degree: int | None = None,
) -> tuple[Tensor, Tensor]:
    """调用 gsplat 渲染单帧。

    Args:
        gs_dict: 含 `xyz (N,3)`, `rot (N,4)`, `scale (N,3)`。
        opacities: `(N,)`
        colors: 当 `sh_degree is None` 时是 `(N, C)` 的 RGB/语义，否则是
            `(N, (D+1)^2, 3)` 的 SH 系数。
        sh_degree: 球谐阶数；None 表示走 colors 直出分支。
    """
    height, width = image_hw
    render_colors, render_alphas, _ = rasterization(
        means=gs_dict["xyz"].float(),
        quats=gs_dict["rot"].float(),
        scales=gs_dict["scale"].float(),
        opacities=opacities.float(),
        colors=colors.float(),
        viewmats=viewmat.unsqueeze(0).float(),
        Ks=K.unsqueeze(0).float(),
        width=width,
        height=height,
        sh_degree=sh_degree,
        render_mode="RGB+ED",
        packed=False,
        backgrounds=backgrounds.float(),
        rasterize_mode="classic",
    )
    return render_colors[0], render_alphas[0]


def _analytic_normals(gs_dict: dict[str, Tensor]) -> Tensor:
    quats = gs_dict["rot"].float()
    scales = gs_dict["scale"].float()
    R = quaternion_to_rotation_matrix(quats)
    min_scale_idx = scales.argmin(dim=-1)
    return R[torch.arange(R.shape[0], device=quats.device), :, min_scale_idx]


def _compose_query_opacity(gs_dict: dict[str, Tensor]) -> Tensor:
    return gs_dict["opacity"].squeeze(-1).clamp(0.0, 1.0)


def render_geom_pass(
    gs_dict: dict[str, Tensor],
    viewmat: Tensor,
    K: Tensor,
    image_hw: tuple[int, int],
    semantic_dim: int,
) -> dict[str, Tensor]:
    """Geometry-semantic render pass with the unified shared-alpha opacity."""
    device = gs_dict["xyz"].device
    opacities = _compose_query_opacity(gs_dict)

    sem_feats = gs_dict["sem"].float()
    analytic_normals = _analytic_normals(gs_dict)
    colors = torch.cat([sem_feats, analytic_normals], dim=-1)

    bg = torch.zeros(colors.shape[-1], device=device)
    bg[0] = 1.0
    rendered, alpha = _render_gaussian_channels(
        gs_dict=gs_dict,
        opacities=opacities,
        colors=colors,
        viewmat=viewmat,
        K=K,
        image_hw=image_hw,
        backgrounds=bg.unsqueeze(0),
    )

    semantic = rendered[..., :semantic_dim]
    normal = rendered[..., semantic_dim:semantic_dim + 3]
    depth = rendered[..., semantic_dim + 3:semantic_dim + 4]
    normal = F.normalize(normal, p=2, dim=-1)

    return {
        "semantic": _hwc_to_chw(semantic),
        "render_normal": _hwc_to_chw(normal),
        "depth": _hwc_to_chw(depth),
        "alpha_shared": _hwc_to_chw(alpha),
    }


def render_rgb_pass(
    gs_dict: dict[str, Tensor],
    viewmat: Tensor,
    K: Tensor,
    image_hw: tuple[int, int],
    bg_color: Tensor,
    sh_degree: int | None = None,
) -> dict[str, Tensor]:
    """RGB render pass with the unified shared-alpha opacity.

    支持两种颜色分支:
    - "sh"：读 `gs_dict["shs"] (N, (D+1)^2, 3)`，按 SH 阶 `sh_degree` 渲染。
    - "rgb"：读 `gs_dict["rgb"] (N, 3)`（旧兼容分支），`sh_degree=None`。
    """
    if "shs" in gs_dict and sh_degree is not None:
        colors = gs_dict["shs"].float()
        sh_arg: int | None = int(sh_degree)
    elif "rgb" in gs_dict:
        colors = gs_dict["rgb"].float()
        sh_arg = None
    else:
        return {}

    opacities = _compose_query_opacity(gs_dict)
    rendered, alpha = _render_gaussian_channels(
        gs_dict=gs_dict,
        opacities=opacities,
        colors=colors,
        viewmat=viewmat,
        K=K,
        image_hw=image_hw,
        backgrounds=bg_color.view(1, -1),
        sh_degree=sh_arg,
    )
    rgb = rendered[..., :3]
    depth = rendered[..., 3:4]
    return {
        "rgb": _hwc_to_chw(rgb),
        "rgb_depth": _hwc_to_chw(depth),
        "alpha_shared": _hwc_to_chw(alpha),
    }


def render_gaussians(
    gs_dict: dict[str, Tensor],
    viewmat: Tensor,
    K: Tensor,
    image_hw: tuple[int, int],
    bg_color: Tensor,
    semantic_dim: int,
    enable_rgb: bool = True,
    sh_degree: int | None = None,
) -> dict[str, Tensor]:
    """Compatibility wrapper returning both passes in a merged dict."""
    geom_out = render_geom_pass(
        gs_dict=gs_dict,
        viewmat=viewmat,
        K=K,
        image_hw=image_hw,
        semantic_dim=semantic_dim,
    )
    rgb_out = {}
    if enable_rgb:
        rgb_out = render_rgb_pass(
            gs_dict=gs_dict,
            viewmat=viewmat,
            K=K,
            image_hw=image_hw,
            bg_color=bg_color,
            sh_degree=sh_degree,
        )

    merged = dict(geom_out)
    merged.update(rgb_out)
    # `alpha` is the shared-opacity image from the geometry pass. Under the
    # unified-alpha design this remains the canonical alpha visualization.
    merged["alpha"] = geom_out["alpha_shared"]
    return merged
