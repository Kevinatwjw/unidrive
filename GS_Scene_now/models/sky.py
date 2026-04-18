"""DGGT-style independent sky gaussian branch."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from gsplat.rendering import rasterization
from torch import Tensor


def _fibonacci_sphere(samples: int, device: torch.device) -> Tensor:
    if samples <= 1:
        return torch.tensor([[0.0, 1.0, 0.0]], device=device, dtype=torch.float32)
    idx = torch.arange(samples, device=device, dtype=torch.float32)
    phi = math.pi * (3.0 - math.sqrt(5.0))
    y = 1.0 - 2.0 * idx / max(samples - 1, 1)
    radius_xy = torch.sqrt((1.0 - y.square()).clamp(min=0.0))
    theta = phi * idx
    x = torch.cos(theta) * radius_xy
    z = torch.sin(theta) * radius_xy
    return torch.stack([x, y, z], dim=-1)


class SkyBackgroundModel(nn.Module):
    """Independent per-view sky gaussians centered at the target camera."""

    def __init__(
        self,
        resolution: int = 96,
        radius: float = 80.0,
        feature_dim: int = 128,
    ) -> None:
        super().__init__()
        self.resolution = int(resolution)
        self.radius = float(radius)
        self.feature_dim = int(feature_dim)

        num_points = max(self.resolution * self.resolution, 1024)
        directions = _fibonacci_sphere(num_points, device=torch.device("cpu"))
        self.register_buffer("directions", directions)
        self.register_buffer(
            "base_rot",
            torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32).repeat(num_points, 1),
        )

        patch_extent = self.radius * math.sqrt(4.0 * math.pi / float(num_points))
        base_scale = torch.full((num_points, 3), patch_extent * 0.6, dtype=torch.float32)
        self.register_buffer("base_scale", base_scale)

        self.default_rgb_logit = nn.Parameter(torch.zeros(1, 3))
        self.base_opacity_logit = nn.Parameter(torch.full((num_points, 1), 0.85))
        self.sky_field = nn.Sequential(
            nn.Linear(self.feature_dim + 3, 128),
            nn.GELU(),
            nn.Linear(128, 128),
            nn.GELU(),
            nn.Linear(128, 4),
        )

    def build_template(
        self,
        *,
        global_feature: Tensor,
    ) -> dict[str, Tensor]:
        """Generate per-frame sky appearance and opacity templates.

        The returned tensors carry all parameter-dependent computation so that
        downstream rendering can consume them without touching module
        parameters outside ``forward``.
        """
        if global_feature.dim() == 1:
            global_feature = global_feature.unsqueeze(0)

        batch_size = global_feature.shape[0]
        dirs = self.directions.to(device=global_feature.device, dtype=global_feature.dtype)
        dirs = dirs.unsqueeze(0).expand(batch_size, -1, -1)
        xyz_offset = dirs * self.radius

        feat = global_feature.unsqueeze(1).expand(-1, dirs.shape[1], -1)
        field_in = torch.cat([feat, dirs], dim=-1)
        field_out = self.sky_field(field_in)
        rgb = torch.sigmoid(field_out[..., :3])
        opacity = torch.sigmoid(
            self.base_opacity_logit.to(device=global_feature.device, dtype=global_feature.dtype).unsqueeze(0)
            + field_out[..., 3:4]
        )

        rot = self.base_rot.to(device=global_feature.device, dtype=global_feature.dtype).unsqueeze(0).expand(
            batch_size, -1, -1,
        )
        scale = self.base_scale.to(device=global_feature.device, dtype=global_feature.dtype).unsqueeze(0).expand(
            batch_size, -1, -1,
        )
        background = torch.sigmoid(
            self.default_rgb_logit.to(device=global_feature.device, dtype=global_feature.dtype),
        ).expand(batch_size, -1)
        return {
            "sky_xyz_offset": xyz_offset,
            "sky_rot": rot,
            "sky_scale": scale,
            "sky_opacity": opacity,
            "sky_rgb_raw": rgb,
            "sky_background": background,
        }

    def render(
        self,
        *,
        camera_center: Tensor,
        global_feature: Tensor,
        target_viewmat: Tensor,
        target_intrinsics: Tensor,
        image_hw: tuple[int, int],
    ) -> dict[str, Tensor]:
        """Render sky gaussians for one target view."""
        sky_template = self.build_template(
            global_feature=global_feature,
        )
        return render_sky_from_template(
            sky_template={key: value[0] for key, value in sky_template.items()},
            camera_center=camera_center,
            target_viewmat=target_viewmat,
            target_intrinsics=target_intrinsics,
            image_hw=image_hw,
        )


def render_sky_from_template(
    *,
    sky_template: dict[str, Tensor],
    camera_center: Tensor,
    target_viewmat: Tensor,
    target_intrinsics: Tensor,
    image_hw: tuple[int, int],
) -> dict[str, Tensor]:
    """Render one target-view sky image from a parameter-free template."""
    if camera_center.dim() == 1:
        camera_center = camera_center.unsqueeze(0)

    xyz_offset = sky_template["sky_xyz_offset"]
    if xyz_offset.dim() == 2:
        xyz_offset = xyz_offset.unsqueeze(0)
    means = (xyz_offset + camera_center.unsqueeze(1)).reshape(-1, 3)

    quats = sky_template["sky_rot"]
    if quats.dim() == 2:
        quats = quats.unsqueeze(0)
    quats = quats.reshape(-1, 4)

    scales = sky_template["sky_scale"]
    if scales.dim() == 2:
        scales = scales.unsqueeze(0)
    scales = scales.reshape(-1, 3)

    opacities = sky_template["sky_opacity"]
    if opacities.dim() == 2:
        opacities = opacities.unsqueeze(0)
    opacities = opacities.reshape(-1)

    colors = sky_template["sky_rgb_raw"]
    if colors.dim() == 2:
        colors = colors.unsqueeze(0)
    colors = colors.reshape(-1, 3)

    background = sky_template["sky_background"]
    if background.dim() == 1:
        background = background.unsqueeze(0)

    height, width = image_hw
    render_colors, render_alphas, _ = rasterization(
        means=means.float(),
        quats=quats.float(),
        scales=scales.float(),
        opacities=opacities.float(),
        colors=colors.float(),
        viewmats=target_viewmat.unsqueeze(0).float(),
        Ks=target_intrinsics.unsqueeze(0).float(),
        width=width,
        height=height,
        sh_degree=None,
        render_mode="RGB+ED",
        packed=False,
        backgrounds=background.float(),
        rasterize_mode="classic",
    )

    return {
        "sky_rgb_raw": render_colors[0, ..., :3].permute(2, 0, 1).contiguous(),
        "sky_alpha": render_alphas[0].permute(2, 0, 1).contiguous(),
    }
