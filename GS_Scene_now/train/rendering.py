"""3D Gaussian rendering helpers."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from gsplat.rendering import rasterization
from torch import Tensor

from utils.rotation import quaternion_to_rotation_matrix


def _render_gaussian_channels(
    *,
    gs_dict: dict[str, Tensor],
    opacities: Tensor,
    colors: Tensor,
    viewmat: Tensor,
    K: Tensor,
    image_hw: tuple[int, int],
    backgrounds: Tensor,
) -> tuple[Tensor, Tensor]:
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
        sh_degree=None,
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
        "semantic": semantic.permute(2, 0, 1).contiguous(),
        "render_normal": normal.permute(2, 0, 1).contiguous(),
        "depth": depth.permute(2, 0, 1).contiguous(),
        "alpha_shared": alpha.permute(2, 0, 1).contiguous(),
    }


def render_rgb_pass(
    gs_dict: dict[str, Tensor],
    viewmat: Tensor,
    K: Tensor,
    image_hw: tuple[int, int],
    bg_color: Tensor,
) -> dict[str, Tensor]:
    """RGB render pass with the unified shared-alpha opacity."""
    if "rgb" not in gs_dict:
        return {}

    opacities = _compose_query_opacity(gs_dict)
    colors = gs_dict["rgb"].float()

    rendered, alpha = _render_gaussian_channels(
        gs_dict=gs_dict,
        opacities=opacities,
        colors=colors,
        viewmat=viewmat,
        K=K,
        image_hw=image_hw,
        backgrounds=bg_color.view(1, -1),
    )
    rgb = rendered[..., :3]
    depth = rendered[..., 3:4]
    return {
        "rgb": rgb.permute(2, 0, 1).contiguous(),
        "rgb_depth": depth.permute(2, 0, 1).contiguous(),
        "alpha_shared": alpha.permute(2, 0, 1).contiguous(),
    }


def render_gaussians(
    gs_dict: dict[str, Tensor],
    viewmat: Tensor,
    K: Tensor,
    image_hw: tuple[int, int],
    bg_color: Tensor,
    semantic_dim: int,
    enable_rgb: bool = True,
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
        )

    merged = dict(geom_out)
    merged.update(rgb_out)
    # `alpha` is the shared-opacity image from the geometry pass. Under the
    # unified-alpha design this remains the canonical alpha visualization.
    merged["alpha"] = geom_out["alpha_shared"]
    return merged
