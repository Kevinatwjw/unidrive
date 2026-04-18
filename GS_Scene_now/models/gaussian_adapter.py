"""高斯适配器。

[Physics] Raw Params -> 3D Gaussian Attributes
将网络的 Raw Logits 转换为物理世界参数。这是连接"网络空间"与"欧氏空间"的桥梁。

四元数格式约定：**[w, x, y, z]** (scalar-first)
这与以下库/框架保持一致：
- gaussian-splatting 官方
- nuScenes / pyquaternion
- gs_render

Open-source reuse references:
- 3D Gaussian Splatting (official):
  https://github.com/graphdeco-inria/gaussian-splatting
- LightGaussian (pruning/compression inspiration):
  https://github.com/VITA-Group/LightGaussian
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat

from utils.rotation import rotation_6d_to_matrix, rotation_matrix_to_quaternion


class GaussianAdapter(nn.Module):
    _KEEP_FLOOR_GROUPS: tuple[tuple[tuple[int, ...], int, float], ...] = (
        ((11, 14, 15), 2, 0.20),
        ((3, 4, 10), 4, 0.35),
        ((2, 7, 8), 5, 0.45),
    )
    _GROUND_IDS: frozenset[int] = frozenset({11, 12, 13, 14, 17, 18, 19})
    _FLAT_IDS: frozenset[int] = frozenset({11, 12, 13, 14, 17, 18, 19})
    """高斯适配器。

    将原始网络 logits 转换为物理世界 3D Gaussian 参数。
    这是一个无状态的模块，负责坐标转换和激活函数应用。
    """

    def __init__(
        self,
        voxel_size: float = 0.4,
        origin: Tuple[float, float, float] = (-40.0, -40.0, -1.0),
        *,
        max_scale_factor: float = 0.6,
        offset_scale: float = 1.5,
        hard_scale_max: float | None = 0.3,
        flat_scale_cap_near: float = 0.04,
        flat_scale_cap_far: float = 0.08,
        query_selection_mode: str = "budget_st",
        min_queries_per_voxel: int | float | None = None,
        base_query_ratio: float = 0.25,
    ) -> None:
        """初始化高斯适配器。

        Args:
            voxel_size: 体素大小（米），默认 0.4。
            origin: 体素网格原点坐标 (x, y, z)，默认 (-40.0, -40.0, -1.0)。
            base_query_ratio: base query 占比，前 K*ratio 个 query 永远保留。
        """
        super().__init__()
        self.voxel_size = voxel_size
        self.base_query_ratio = float(base_query_ratio)
        # 尺度/偏移约束（参考 FreGS/Micro-Splatting：过大高斯导致 over-blending 模糊）
        # - max_scale_factor: 最大尺度 = voxel_size * factor；0.5 允许适度跨体素，>1 易融成一块
        # - offset_scale: 偏移范围 ±0.5*voxel_size*scale；1.0=半体素内，>1 易边界模糊
        # - hard_scale_max: 训练时硬 clamp 上限（米），快速收紧大球；None 表示不启用
        self.max_scale_factor = float(max_scale_factor)
        self.offset_scale = float(offset_scale)
        self.hard_scale_max = float(hard_scale_max) if hard_scale_max is not None else None
        self.flat_scale_cap_near = float(flat_scale_cap_near)
        self.flat_scale_cap_far = float(flat_scale_cap_far)
        if query_selection_mode not in {"soft", "budget_st"}:
            raise ValueError(f"Unsupported query_selection_mode: {query_selection_mode}")
        self.query_selection_mode = query_selection_mode

        # 注册 origin 为 buffer（不参与梯度更新，但会随模型保存/加载）
        self.register_buffer(
            "origin", torch.tensor(origin, dtype=torch.float32)
        )  # [3]

    def _build_semantic_keep_floor(
        self,
        sem_ids: torch.Tensor | None,
        num_queries: int,
        dtype: torch.dtype,
    ) -> torch.Tensor | None:
        """Build a semantic-specific lower bound for the fixed-K keep budget."""
        if sem_ids is None:
            return None
        sem_ids = rearrange(sem_ids, "... -> (...)")
        if sem_ids.numel() == 0:
            return None

        sem_ids = sem_ids.long()
        floor = torch.zeros((sem_ids.shape[0], 1), device=sem_ids.device, dtype=dtype)
        for class_ids, min_count, ratio in self._KEEP_FLOOR_GROUPS:
            class_mask = torch.zeros_like(sem_ids, dtype=torch.bool)
            for cls_id in class_ids:
                class_mask |= sem_ids == int(cls_id)
            if not class_mask.any():
                continue
            floor_value = max(float(min_count), float(ratio) * float(num_queries))
            floor = torch.where(
                rearrange(class_mask, "n -> n 1"),
                floor.new_full((sem_ids.shape[0], 1), floor_value),
                floor,
            )
        return floor

    @staticmethod
    def _world_up_geometry_stats(
        rot_matrix: torch.Tensor,
        scale: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        world_up_proj = rot_matrix[..., 2, :].abs()
        up_axis_idx = world_up_proj.argmax(dim=-1, keepdim=True)
        up_alignment = world_up_proj.gather(dim=-1, index=up_axis_idx)
        vertical_extent = (world_up_proj * scale).sum(dim=-1, keepdim=True)
        return up_axis_idx, up_alignment, vertical_extent

    def _apply_semantic_scale_caps(
        self,
        *,
        scale: torch.Tensor,
        rot_matrix: torch.Tensor,
        decode_sem_ids: torch.Tensor | None,
        dist_factor: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        up_axis_idx, up_alignment, vertical_extent = self._world_up_geometry_stats(rot_matrix, scale)
        if decode_sem_ids is None:
            return scale, up_alignment, vertical_extent

        if scale.dim() == 3:
            sem_grid = decode_sem_ids.long().reshape(-1, 1).expand(-1, scale.shape[1])
        else:
            sem_grid = decode_sem_ids.long().reshape(-1)
        flat_mask = torch.zeros_like(sem_grid, dtype=torch.bool)
        for cls_id in self._FLAT_IDS:
            flat_mask |= sem_grid == cls_id
        if not flat_mask.any():
            return scale, up_alignment, vertical_extent

        flat_mask = flat_mask.unsqueeze(-1)
        vertical_cap = torch.lerp(
            scale.new_full(scale.shape, self.flat_scale_cap_near),
            scale.new_full(scale.shape, self.flat_scale_cap_far),
            dist_factor.expand_as(scale),
        )
        lateral_cap = vertical_cap * 2.0
        axis_shape = (1, 1, 3) if scale.dim() == 3 else (1, 3)
        axis_ids = torch.arange(3, device=scale.device).view(*axis_shape)
        up_axis_mask = axis_ids == up_axis_idx
        per_axis_cap = torch.where(up_axis_mask, vertical_cap, lateral_cap)
        scale = torch.where(flat_mask, torch.minimum(scale, per_axis_cap), scale)
        _, up_alignment, vertical_extent = self._world_up_geometry_stats(rot_matrix, scale)
        return scale, up_alignment, vertical_extent

    def forward(
        self,
        raw_outputs: Dict[str, torch.Tensor],
        voxel_coords: torch.Tensor,
        return_stats: bool = False,
        quota_warmup_active: bool = False,
        quota_warmup_floor_ratio: float | None = None,
    ) -> Dict[str, torch.Tensor] | tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """Convert raw network outputs into flattened Gaussian attributes."""
        N, K = raw_outputs["xyz"].shape[:2]

        # 1. XYZ: 局部偏移 + 体素中心
        #    使用 scaled-sigmoid，将偏移单位范围扩展到 [-1, 1]，
        #    减少 Sigmoid 在边界处的梯度饱和问题，使高斯更易跨越体素边界。
        local_offset_unit = torch.sigmoid(raw_outputs["xyz"]) * 2.0 - 1.0  # [N, K, 3]

        # 可选的子体素 anchors（由 GeoRefiner 提供）:
        # raw_outputs.get("anchor_offsets") 约定为 [N, K, 3]，坐标系与 local_offset_unit 一致，
        # 表示每个 query 在体素内部的固定子体素偏移（例如 2x2 子格）。
        anchor_offsets = raw_outputs.get("anchor_offsets", None)

        voxel_coords_float = voxel_coords.float()
        centers = (
            (voxel_coords_float + 0.5) * self.voxel_size
            + rearrange(self.origin, "d -> 1 d")
        )
        if anchor_offsets is not None:
            if anchor_offsets.shape[:2] != local_offset_unit.shape[:2]:
                raise ValueError(
                    f"anchor_offsets shape {anchor_offsets.shape} incompatible with "
                    f"xyz logits {tuple(local_offset_unit.shape)}"
                )
            total_offset = local_offset_unit + anchor_offsets.to(local_offset_unit.dtype)
        else:
            total_offset = local_offset_unit

        phys_xyz = (
            rearrange(centers, "n d -> n 1 d")
            + total_offset * (self.voxel_size * self.offset_scale)
        )

        # 2. Rotation: 6D → 旋转矩阵 → 四元数
        rot_matrix = rotation_6d_to_matrix(raw_outputs["rot"])
        rot = rotation_matrix_to_quaternion(rot_matrix)

        # 3. Scale: softplus + 距离自适应上限
        #    参考 GaussianFormer (nuScenes): scale_range=[0.08, 0.64], max 0.3m @ 0.5m voxel
        #    参考 Octree-GS: per-level scale ceiling
        decode_sem_ids = raw_outputs.get("decode_sem_ids")
        scale = F.softplus(raw_outputs["scale"] - 4.0)

        # 距离自适应 scale 上限：近场紧凑、远场宽松
        base_max = self.voxel_size * self.max_scale_factor
        dist = torch.linalg.norm(phys_xyz[..., :2], dim=-1, keepdim=True)  # [N,K,1]
        dist_factor = torch.clamp((dist - 25.0) / 25.0, 0.0, 1.0)
        adaptive_max = base_max * (1.0 + 0.5 * dist_factor)
        scale = torch.min(scale, adaptive_max)
        # 训练时硬 clamp：快速收紧大球，下一轮前向即生效（超出部分梯度为 0）
        if self.hard_scale_max is not None:
            scale = torch.clamp_max(scale, self.hard_scale_max)
        scale, flat_up_alignment, flat_vertical_extent = self._apply_semantic_scale_caps(
            scale=scale,
            rot_matrix=rot_matrix,
            decode_sem_ids=decode_sem_ids,
            dist_factor=dist_factor,
        )

        # 4. Unified query opacity
        query_opacity = torch.sigmoid(raw_outputs["opacity"])

        # 5. Semantic: 直接传递
        sem = raw_outputs["sem"]

        # 6. Gamma (lifespan confidence): DGGT head_act.py 风格
        # conf_out = 1 / (relu(conf) + eps)
        gamma = 1.0 / (F.relu(raw_outputs["conf"]) + 1e-4)

        # 7. Importance-first query selection
        importance = raw_outputs.get("importance")
        if importance is None:
            importance = query_opacity.new_ones((N, K, 1))
        importance = importance.clamp(0.0, 1.0)
        query_keep = None
        N_base = max(1, int(K * self.base_query_ratio))
        soft_count_keep = raw_outputs.get("soft_count_keep")
        if soft_count_keep is None:
            soft_count_keep = importance.new_full((N, 1), float(N_base))
        soft_count_floor = torch.maximum(
            soft_count_keep,
            soft_count_keep.new_full((N, 1), float(N_base)),
        )
        if quota_warmup_active and quota_warmup_floor_ratio is not None:
            warmup_floor = float(quota_warmup_floor_ratio) * float(K)
            soft_count_floor = torch.maximum(
                soft_count_floor,
                soft_count_floor.new_full((N, 1), warmup_floor),
            )
        keep_count = soft_count_floor.round().clamp(1, K).long()
        query_keep = self._build_budget_topk_mask(
            importance=rearrange(importance, "n k 1 -> n k"),
            keep_count=keep_count,
        )
        opacity = query_opacity

        # 8. RGB: sigmoid 激活（如果提供了 rgb logits）
        rgb = None
        if "rgb" in raw_outputs:
            rgb = torch.sigmoid(raw_outputs["rgb"])  # [N, K, 3]

        def flatten(x: torch.Tensor) -> torch.Tensor:
            return rearrange(x, "n k ... -> (n k) ...")

        result = {
            "xyz": flatten(phys_xyz),
            "rot": flatten(rot),
            "scale": flatten(scale),
            "opacity": flatten(opacity),
            "sem": flatten(sem),
            "gamma": flatten(gamma),
            "feature_proto": flatten(F.normalize(sem, dim=-1)),
            "flat_up_alignment": flatten(flat_up_alignment),
            "flat_vertical_extent": flatten(flat_vertical_extent),
        }

        if rgb is not None:
            result["rgb"] = flatten(rgb)

        result["importance"] = flatten(importance)
        result["query_keep"] = flatten(
            rearrange(query_keep, "n k -> n k 1").to(dtype=opacity.dtype)
        )
        result["soft_count_keep"] = soft_count_keep.repeat_interleave(K, dim=0)
        result["soft_count_floor"] = soft_count_floor.repeat_interleave(K, dim=0)
        if "complexity_score" in raw_outputs:
            result["complexity_score"] = raw_outputs["complexity_score"].repeat_interleave(K, dim=0)
        if "boundary_prior" in raw_outputs:
            result["boundary_prior"] = raw_outputs["boundary_prior"].repeat_interleave(K, dim=0)
        if "keep_ratio" in raw_outputs:
            result["keep_ratio"] = raw_outputs["keep_ratio"].repeat_interleave(K, dim=0)

        if not return_stats:
            return result
        query_occ = self._compute_query_occupancy(opacity, scale)
        voxel_prob = 1.0 - torch.prod(1.0 - query_occ, dim=1)
        sem_weight = rearrange(query_occ, "n k 1 -> n k")
        sem_norm = sem_weight.sum(dim=1, keepdim=True).clamp(min=1e-6)
        voxel_sem = (
            sem * rearrange(sem_weight, "n k -> n k 1")
        ).sum(dim=1) / sem_norm
        voxel_stats: Dict[str, torch.Tensor] = {
            "voxel_prob": voxel_prob,
            "voxel_sem": voxel_sem,
            "query_occ": query_occ,
            "importance": importance,
            "query_keep": rearrange(query_keep, "n k -> n k 1").to(dtype=opacity.dtype),
            "soft_count_keep": soft_count_keep,
            "soft_count_floor": soft_count_floor,
            "opacity": opacity,
            "flat_up_alignment": flat_up_alignment,
            "flat_vertical_extent": flat_vertical_extent,
        }
        for key in ("complexity_score", "boundary_prior", "keep_ratio"):
            if key in raw_outputs:
                voxel_stats[key] = raw_outputs[key]
        return result, voxel_stats

    def forward_from_points(
        self,
        raw_dict: Dict[str, torch.Tensor],
        point_xyz: torch.Tensor,
        source_type: int,
        return_stats: bool = False,
    ) -> Dict[str, torch.Tensor] | tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """Activate RGB-seeded or already-point-based gaussian parameters.

        Args:
            raw_dict: point-wise raw parameters with shape [N, C].
            point_xyz: physical point coordinates [N, 3] in ego/canonical space.
            source_type: 0=occ_static, 1=occ_dynamic, 2=rgb_static.
        """
        N = point_xyz.shape[0]
        device = point_xyz.device
        if N == 0:
            sem_dim = raw_dict["sem"].shape[-1]
            feature_dim = raw_dict.get("feature_proto", raw_dict["sem"]).shape[-1]
            empty = {
                "xyz": point_xyz.new_empty((0, 3)),
                "rot": point_xyz.new_empty((0, 4)),
                "scale": point_xyz.new_empty((0, 3)),
                "opacity": point_xyz.new_empty((0, 1)),
                "importance": point_xyz.new_empty((0, 1)),
                "query_keep": point_xyz.new_empty((0, 1)),
                "soft_count_keep": point_xyz.new_empty((0, 1)),
                "soft_count_floor": point_xyz.new_empty((0, 1)),
                "sem": point_xyz.new_empty((0, sem_dim)),
                "gamma": point_xyz.new_empty((0, 1)),
                "feature_proto": point_xyz.new_empty((0, feature_dim)),
                "flat_up_alignment": point_xyz.new_empty((0, 1)),
                "flat_vertical_extent": point_xyz.new_empty((0, 1)),
                "source_type": torch.empty(0, 1, device=device, dtype=point_xyz.dtype),
            }
            if "rgb" in raw_dict:
                empty["rgb"] = point_xyz.new_empty((0, 3))
            if "batch_idx" in raw_dict:
                empty["batch_idx"] = raw_dict["batch_idx"].new_empty((0,))
            if "sem_logits" in raw_dict:
                empty["sem_logits"] = raw_dict["sem_logits"].new_empty((0, raw_dict["sem_logits"].shape[-1]))
            if "view_idx" in raw_dict:
                empty["view_idx"] = raw_dict["view_idx"].new_empty((0,))
            return (empty, {}) if return_stats else empty

        rot_matrix = rotation_6d_to_matrix(raw_dict["rot"])
        rot = rotation_matrix_to_quaternion(rot_matrix)

        scale = F.softplus(raw_dict["scale"] - 4.0)
        base_max = self.voxel_size * self.max_scale_factor
        dist = torch.linalg.norm(point_xyz[..., :2], dim=-1, keepdim=True)
        dist_factor = torch.clamp((dist - 25.0) / 25.0, 0.0, 1.0)
        adaptive_max = base_max * (1.0 + 0.5 * dist_factor)
        scale = torch.min(scale, adaptive_max)
        if self.hard_scale_max is not None:
            scale = torch.clamp_max(scale, self.hard_scale_max)
        decode_sem_ids = raw_dict.get("decode_sem_ids")
        scale, flat_up_alignment, flat_vertical_extent = self._apply_semantic_scale_caps(
            scale=scale,
            rot_matrix=rot_matrix,
            decode_sem_ids=decode_sem_ids,
            dist_factor=dist_factor,
        )

        opacity = torch.sigmoid(raw_dict["opacity"])
        importance = raw_dict.get("importance")
        if importance is None:
            importance = torch.ones_like(opacity)
        importance = importance.clamp(0.0, 1.0)
        query_keep = torch.ones_like(opacity)
        soft_count_keep = torch.ones_like(opacity)
        soft_count_floor = torch.ones_like(opacity)
        sem = raw_dict["sem"]
        gamma = 1.0 / (F.relu(raw_dict["conf"]) + 1e-4)
        feature_proto = raw_dict.get("feature_proto")
        if feature_proto is None:
            feature_proto = sem
        feature_proto = F.normalize(feature_proto, dim=-1)

        result: Dict[str, torch.Tensor] = {
            "xyz": point_xyz,
            "rot": rot,
            "scale": scale,
            "opacity": opacity,
            "importance": importance,
            "query_keep": query_keep,
            "soft_count_keep": soft_count_keep,
            "soft_count_floor": soft_count_floor,
            "sem": sem,
            "gamma": gamma,
            "source_type": point_xyz.new_full((N, 1), float(source_type)),
            "feature_proto": feature_proto,
            "flat_up_alignment": flat_up_alignment,
            "flat_vertical_extent": flat_vertical_extent,
        }
        if "rgb" in raw_dict:
            result["rgb"] = torch.sigmoid(raw_dict["rgb"])
        for key in ("batch_idx", "sem_logits", "view_idx"):
            if key in raw_dict:
                result[key] = raw_dict[key]

        if not return_stats:
            return result
        return result, {
            "voxel_prob": result["opacity"],
            "voxel_sem": result["sem"],
        }

    @staticmethod
    def _build_budget_topk_mask(
        importance: torch.Tensor,
        keep_count: torch.Tensor,
    ) -> torch.Tensor:
        """Build per-voxel top-k keep mask directly from importance."""
        if importance.dim() != 2:
            raise ValueError(f"'importance' should be [N,K], got {tuple(importance.shape)}")
        if keep_count.dim() != 2 or keep_count.shape[-1] != 1:
            raise ValueError(f"'keep_count' should be [N,1], got {tuple(keep_count.shape)}")

        n_voxels, num_queries = importance.shape
        keep_count = rearrange(keep_count, "n 1 -> n").clamp(1, num_queries).long()

        tie_break = torch.linspace(
            0.0,
            1e-6,
            num_queries,
            device=importance.device,
            dtype=importance.dtype,
        )
        sorted_idx = torch.argsort(
            importance + rearrange(tie_break, "k -> 1 k"),
            dim=-1,
            descending=True,
        )
        rank = torch.empty_like(sorted_idx)
        base_rank = repeat(
            rearrange(
                torch.arange(num_queries, device=importance.device),
                "k -> 1 k",
            ),
            "1 k -> n k",
            n=n_voxels,
        )
        rank.scatter_(1, sorted_idx, base_rank)
        return rank < rearrange(keep_count, "n -> n 1")

    def _compute_query_occupancy(
        self,
        opacity: torch.Tensor,
        scale: torch.Tensor,
    ) -> torch.Tensor:
        """将 query 级 opacity + scale 转为概率占用强度。

        使用 scale-aware penalty 抑制“大而虚”的高斯在 occupancy 上过度重叠。
        这不是完整 voxel splatting，而是面向 source-voxel supervision 的
        probabilistic superposition 近似。
        """
        scale_mean = scale.mean(dim=-1, keepdim=True)
        compactness = torch.exp(-scale_mean / max(self.voxel_size, 1e-6))
        return (opacity * compactness).clamp(0.0, 1.0)

    @staticmethod
    @torch.no_grad()
    def prune_by_opacity(
        gs_dict: Dict[str, torch.Tensor],
        threshold: float = 0.05,
    ) -> Dict[str, torch.Tensor]:
        """Inference-time opacity pruning — remove near-transparent Gaussians.

        Args:
            gs_dict: Flattened Gaussian dict from ``forward`` (all ``[M, ...]``).
            threshold: Minimum opacity to keep.

        Returns:
            Pruned dict with only surviving Gaussians.
        """
        mask = rearrange(gs_dict["opacity"], "n 1 -> n") > threshold
        return {k: v[mask] for k, v in gs_dict.items()}

    @staticmethod
    @torch.no_grad()
    def prune_by_combined_score(
        gs_dict: Dict[str, torch.Tensor],
        threshold: float = 0.05,
        semantic_priority: Dict[int, float] | None = None,
    ) -> Dict[str, torch.Tensor]:
        """Prune by structural score, with optional semantic priority."""
        score = rearrange(gs_dict["opacity"], "n 1 -> n").clone()

        if semantic_priority is not None and "sem" in gs_dict:
            sem_ids = gs_dict["sem"].argmax(dim=-1)
            pri = torch.ones_like(score)
            for cls_id, weight in semantic_priority.items():
                pri = torch.where(sem_ids == int(cls_id), pri.new_full((), float(weight)), pri)
            score = score * pri

        mask = score > threshold
        return {k: v[mask] for k, v in gs_dict.items()}

    # nuScenes 静态结构类：保留较弱但结构可信的高斯，不参与激进裁切
    _STRUCTURE_WHITELIST_IDS: tuple[int, ...] = (11, 12, 13, 14, 15)

    @staticmethod
    @torch.no_grad()
    def prune_by_visibility_then_quota(
        gs_dict: Dict[str, torch.Tensor],
        opacity_keep: float = 0.03,
        combined_keep: float = 0.015,
        structure_opacity_min: float = 0.02,
        max_gaussians: int = 0,
    ) -> Dict[str, torch.Tensor]:
        """Two-stage conservative pruning driven by cull score."""
        op = rearrange(gs_dict["opacity"], "n 1 -> n")
        score = op.clone()

        keep = (op > opacity_keep) | (score > combined_keep)
        if "sem" in gs_dict:
            sem_ids = gs_dict["sem"].argmax(dim=-1)
            for sid in GaussianAdapter._STRUCTURE_WHITELIST_IDS:
                keep = keep | ((sem_ids == sid) & (op > structure_opacity_min))

        if not keep.any():
            keep = op > 0.01  # fallback
        out = {k: v[keep] for k, v in gs_dict.items()}

        if max_gaussians > 0 and out["xyz"].shape[0] > max_gaussians:
            score_trim = score[keep]
            _, idx = torch.topk(score_trim, k=max_gaussians, largest=True)
            out = {k: v[idx] for k, v in out.items()}
        return out

    @staticmethod
    @torch.no_grad()
    def export_ply(
        gs_dict: Dict[str, torch.Tensor],
        out_path: str | Path,
        sem_dim: int,
        color_mode: str = "auto",
    ) -> Path:
        """导出 Hybrid PLY (binary little endian)。

        格式兼容 SuperSplat / CloudCompare / MeshLab：
        - 所有属性均为 float32（无 uchar，避免混合类型解析问题）
        - 3DGS 标准字段在前: x y z nx ny nz f_dc_0..2 opacity scale_0..2 rot_0..3
        - Debug 辅助字段在后: red green blue (float [0,1]) opacity_sigmoid

        Args:
            color_mode: 颜色来源选择
                - "auto": 有 rgb 则用 RGB，否则用语义调色板（默认）
                - "rgb": 强制用模型预测 RGB，无则报错
                - "semantic": 强制用语义调色板（SuperSplat 显示类别色块）
                - "both": 导出两个文件，out_path 基础上加 _rgb / _semantic 后缀
        """
        out_path = Path(out_path)
        if color_mode == "both":
            base = out_path.parent / out_path.stem
            GaussianAdapter.export_ply(gs_dict, f"{base}_rgb.ply", sem_dim, color_mode="rgb")
            GaussianAdapter.export_ply(gs_dict, f"{base}_semantic.ply", sem_dim, color_mode="semantic")
            return out_path

        for k in ("xyz", "scale", "rot", "opacity", "sem"):
            if k not in gs_dict:
                raise KeyError(f"Missing '{k}' in gs_dict for export_ply")

        xyz = gs_dict["xyz"].detach().cpu().float().numpy()          # [N,3]
        scale = gs_dict["scale"].detach().cpu().float().numpy()       # [N,3]
        rot = gs_dict["rot"].detach().cpu().float().numpy()           # [N,4] wxyz
        opacity = rearrange(
            gs_dict["opacity"].detach().cpu().float(), "n 1 -> n"
        ).numpy()  # [N]
        sem = gs_dict["sem"].detach().cpu().float()
        if sem.dim() != 2 or sem.shape[1] != sem_dim:
            raise ValueError(f"'sem' should be [N,{sem_dim}], got {tuple(sem.shape)}")

        n = xyz.shape[0]
        use_rgb = (
            (color_mode == "rgb" and "rgb" in gs_dict)
            or (color_mode == "auto" and "rgb" in gs_dict)
        )
        if color_mode == "rgb" and "rgb" not in gs_dict:
            raise KeyError("color_mode='rgb' but 'rgb' not in gs_dict (enable_rgb?)")

        if use_rgb:
            rgb01 = gs_dict["rgb"].detach().cpu().float().numpy()
            # Ensure shape [n, 3]; numpy reshape here is sufficient and avoids
            # Einops restrictions on anonymous non-unit axes in rearrange.
            rgb01 = rgb01.reshape(-1, 3)
            rgb01 = np.clip(rgb01, 0.0, 1.0).astype(np.float32)
        else:
            cls = sem.argmax(dim=-1).numpy().astype(np.int32)
            from utils.metrics import NUSCENES_OCC3D_PALETTE
            palette = NUSCENES_OCC3D_PALETTE
            if sem_dim > palette.shape[0]:
                ext = np.zeros((sem_dim - palette.shape[0], 3), dtype=np.uint8)
                for i in range(ext.shape[0]):
                    j = palette.shape[0] + i
                    ext[i] = [(37*j+17) % 255, (73*j+59) % 255, (109*j+101) % 255]
                palette = np.concatenate([palette, ext], axis=0)
            rgb_u8 = palette[np.clip(cls, 0, palette.shape[0] - 1)]
            rgb01 = rgb_u8.astype(np.float32) / 255.0

        eps = 1e-6
        c0 = 0.28209479177387814

        normals = np.zeros((n, 3), dtype=np.float32)
        f_dc = (rgb01 - 0.5) / c0
        opacity_logit = np.log(
            np.clip(opacity, eps, 1.0 - eps) / np.clip(1.0 - opacity, eps, 1.0)
        ).astype(np.float32)
        scale_log = np.log(np.clip(scale, eps, None)).astype(np.float32)

        # f_rest: SuperSplat/PlayCanvas 期望 f_rest_0..44，本模型仅用 f_dc，其余填 0
        f_rest = np.zeros((n, 45), dtype=np.float32)

        # numpy 结构化数组 → 一次性写入，兼容 SuperSplat / graphdeco-inria 3DGS PLY
        f_rest_names = tuple(f"f_rest_{i}" for i in range(45))
        dtype = np.dtype([
            ("x", np.float32), ("y", np.float32), ("z", np.float32),
            ("nx", np.float32), ("ny", np.float32), ("nz", np.float32),
            ("f_dc_0", np.float32), ("f_dc_1", np.float32), ("f_dc_2", np.float32),
            ("opacity", np.float32),
            ("scale_0", np.float32), ("scale_1", np.float32), ("scale_2", np.float32),
            ("rot_0", np.float32), ("rot_1", np.float32),
            ("rot_2", np.float32), ("rot_3", np.float32),
            *((name, np.float32) for name in f_rest_names),
            # debug fields (float [0,1] RGB, original sigmoid opacity)
            ("red", np.float32), ("green", np.float32), ("blue", np.float32),
            ("opacity_sigmoid", np.float32),
        ])
        verts = np.empty(n, dtype=dtype)
        verts["x"], verts["y"], verts["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
        verts["nx"], verts["ny"], verts["nz"] = normals[:, 0], normals[:, 1], normals[:, 2]
        verts["f_dc_0"], verts["f_dc_1"], verts["f_dc_2"] = f_dc[:, 0], f_dc[:, 1], f_dc[:, 2]
        verts["opacity"] = opacity_logit
        verts["scale_0"], verts["scale_1"], verts["scale_2"] = (
            scale_log[:, 0], scale_log[:, 1], scale_log[:, 2])
        # rot: model convention [w,x,y,z]; 3DGS PLY convention rot_0=x,rot_1=y,rot_2=z,rot_3=w
        verts["rot_0"], verts["rot_1"], verts["rot_2"], verts["rot_3"] = (
            rot[:, 1], rot[:, 2], rot[:, 3], rot[:, 0])
        for i in range(45):
            verts[f"f_rest_{i}"] = f_rest[:, i]
        verts["red"], verts["green"], verts["blue"] = rgb01[:, 0], rgb01[:, 1], rgb01[:, 2]
        verts["opacity_sigmoid"] = opacity.astype(np.float32)

        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        props = "\n".join(f"property float {name}" for name in dtype.names)
        header = (
            f"ply\nformat binary_little_endian 1.0\n"
            f"element vertex {n}\n{props}\nend_header\n"
        ).encode("ascii")

        with out_path.open("wb") as f:
            f.write(header)
            f.write(verts.tobytes())

        return out_path
