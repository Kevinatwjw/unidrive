"""主模型入口（组装器）。

[Assembler] Main Entry. Imports & assembles encoder, decoder, heads.
这是组装器，只负责导入和连接各个模块，不包含重逻辑。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, List, Optional

if TYPE_CHECKING:
    from config import ModelConfig

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .bev_encoder import BEVFeatureEncoder
from .gaussian_adapter import GaussianAdapter
from .heads import PredictionHeads
from .sparse_encoder import SparseEncoder, SparseEncoderSpconv
from .transformer import BudgetAwareGaussianDecoder
from .image_encoder import (
    RGBEncoder,
    ColorHead,
    DenseColorDecoder,
    MultiFrameColorInjector,
)
from .sparse_color_propagation import SparseColorPropagation
from .sky import SkyBackgroundModel


class GeoRefiner(nn.Module):
    """几何细化器主模型（组装器）。

    整合稀疏 CNN 编码器、BEV 编码器、Transformer Decoder 和输出头，
    构成完整的模型架构。预测每个体素的 K 个 3D Gaussian。

    v5 架构:
    - BudgetAwareGaussianDecoder: complexity-aware budget/count + soft active mask
    - RGBEncoder: DINOv2 + Alternating Attention 编码首帧多视角 RGB
    - MultiFrameColorInjector: 将首帧 RGB/特征投影到多帧体素
    - ColorHead: 多源融合颜色预测
    """

    def __init__(
        self,
        num_classes: int = 20,
        dim: int = 128,
        num_queries: int = 16,
        semantic_dim: int = 20,
        anchor_pe_scale: float = 4.0,
        num_layers: int = 2,
        nhead: int = 8,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        bev_in_channels: int = 18,
        bev_out_channels: int = 32,
        bev_layers: Optional[List[int]] = None,
        use_checkpoint: bool = False,
        sparse_backend: str = "spconv",
        sparse_use_unet: bool = True,
        attn_backend: str = "flash",
        attn_fallback: str = "sdpa_math",
        attn_force_fp32: bool = True,
        # RGB 模块参数
        enable_rgb: bool = True,
        rgb_embed_dim: int = 1024,
        rgb_depth: int = 12,
        rgb_num_heads: int = 16,
        rgb_patch_embed: str = "dinov2_vitl14_reg",
        rgb_freeze_backbone: bool = True,
        rgb_freeze_attention: bool = True,
        rgb_pretrained_path: Optional[str] = None,
        vggt_ckpt_path: Optional[str] = None,
        color_chunk_n: int = 128,
        rgb_dense_decoder: bool = False,
        rgb_dense_hidden_dim: int = 256,
        rgb_dpt_fusion: bool = False,
        rgb_dpt_out_channels: Optional[list[int]] = None,
        rgb_intermediate_layer_idx: Optional[list[int]] = None,
        query_selection_mode: str = "budget_st",
        enable_semantic_quota: bool = True,
        quota_warmup_floor_ratio: float = 0.70,
        opacity_init_bias: float = -0.3,
        initial_hard_scale_max: float = 0.28,
        base_query_ratio: float = 0.25,
        rgb_backprop_ratio: float = 0.0,
        prop_delta_max: float = 1.25,
        prop_support_floor: float = 0.0,
        prop_support_scale: float = 1.0,
        proj_footprint_weight: float = 1.0,
        view_coverage_weight: float = 1.0,
        expected_depth_weight: float = 1.0,
        flat_scale_cap_near: float = 0.04,
        flat_scale_cap_far: float = 0.08,
        enable_sky: bool = True,
        sky_resolution: int = 96,
        sky_radius: float = 80.0,
    ) -> None:
        super().__init__()

        self.num_classes = num_classes
        self.dim = dim
        self.num_queries = num_queries
        self.semantic_dim = semantic_dim
        self.enable_rgb = enable_rgb
        self.enable_sky = bool(enable_sky)
        self.use_dense_color_decoder = rgb_dense_decoder
        self.enable_semantic_quota = bool(enable_semantic_quota)
        self.quota_warmup_floor_ratio = float(quota_warmup_floor_ratio)
        self.color_chunk_n = max(int(color_chunk_n), 1)
        self.rgb_backprop_ratio = float(rgb_backprop_ratio)

        # 1. 语义嵌入
        self.sem_embedding = nn.Embedding(num_classes, dim)

        # 1.1 OCC 语义先验
        self.occ_sem_shortcut = nn.Linear(num_classes, semantic_dim, bias=True)
        if num_classes == semantic_dim:
            nn.init.eye_(self.occ_sem_shortcut.weight)
            nn.init.zeros_(self.occ_sem_shortcut.bias)
        else:
            nn.init.normal_(self.occ_sem_shortcut.weight, std=0.02)
            nn.init.zeros_(self.occ_sem_shortcut.bias)


        # 2. 稀疏 3D CNN 编码器
        self.sparse_backend = sparse_backend
        if sparse_backend == "torchsparse":
            self.sparse_encoder = SparseEncoder(
                in_channels=dim,
                base_channels=dim,
                num_layers=2,
                use_unet=sparse_use_unet,
                bev_channels=bev_out_channels,
                use_checkpoint=use_checkpoint,
            )
        elif sparse_backend == "spconv":
            self.sparse_encoder = SparseEncoderSpconv(
                in_channels=dim,
                base_channels=dim,
                num_layers=2,
                use_unet=sparse_use_unet,
                bev_channels=bev_out_channels,
                use_checkpoint=use_checkpoint,
            )
        else:
            raise ValueError(f"Unsupported sparse_backend={sparse_backend}")

        # 3. BEV 特征编码器
        if bev_layers is None:
            bev_layers = [2, 2]
        self.bev_encoder = BEVFeatureEncoder(
            in_channels=bev_in_channels,
            out_channels=bev_out_channels,
            layers=bev_layers,
        )

        # 4. 预算感知高斯解码器（budget/count + importance + 初始化内生）
        self.transformer = BudgetAwareGaussianDecoder(
            dim=dim,
            max_queries=num_queries,
            num_classes=num_classes,
            num_layers=num_layers,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            anchor_pe_scale=anchor_pe_scale,
            use_checkpoint=use_checkpoint,
            attn_backend=attn_backend,
            attn_fallback=attn_fallback,
            attn_force_fp32=attn_force_fp32,
            enable_semantic_quota=enable_semantic_quota,
            proj_footprint_weight=proj_footprint_weight,
            view_coverage_weight=view_coverage_weight,
            expected_depth_weight=expected_depth_weight,
        )

        # 5. 输出头
        self.heads = PredictionHeads(
            dim=dim,
            semantic_dim=semantic_dim,
            opacity_init_bias=opacity_init_bias,
        )

        # 5. Gaussian 适配器（物理层）
        self.gaussian_adapter = GaussianAdapter(
            voxel_size=0.4,
            origin=torch.tensor([-40.0, -40.0, -1.0]),
            max_scale_factor=0.7,
            offset_scale=1.5,
            hard_scale_max=initial_hard_scale_max,
            flat_scale_cap_near=flat_scale_cap_near,
            flat_scale_cap_far=flat_scale_cap_far,
            query_selection_mode=query_selection_mode,
            base_query_ratio=base_query_ratio,
        )

        # 6. RGB 模块（可选）
        self._rgb_dpt_fusion = rgb_dpt_fusion
        if enable_rgb:
            self.rgb_encoder = RGBEncoder(
                patch_embed=rgb_patch_embed,
                embed_dim=rgb_embed_dim,
                depth=rgb_depth,
                num_heads=rgb_num_heads,
                freeze_backbone=rgb_freeze_backbone,
                freeze_attention=rgb_freeze_attention,
                intermediate_layer_idx=rgb_intermediate_layer_idx,
            )
            if vggt_ckpt_path is not None:
                self.rgb_encoder.load_vggt_aggregator(vggt_ckpt_path)
            elif rgb_pretrained_path is not None:
                self.rgb_encoder.load_pretrained_backbone(rgb_pretrained_path)
            self.color_injector = MultiFrameColorInjector(img_dim=rgb_embed_dim)
            self.color_propagation = SparseColorPropagation(
                color_dim=3,
                hidden_dim=32,
                num_blocks=2,
                kernel_size=3,
                delta_max=prop_delta_max,
                support_floor=prop_support_floor,
                support_scale=prop_support_scale,
            )
            self.color_head = ColorHead(
                voxel_dim=dim,
                img_dim=rgb_embed_dim,
                hidden_dim=256,
                num_layers=3,
                chunk_n=self.color_chunk_n,
                delta_max=prop_delta_max,
            )
            self.dense_color_decoder = DenseColorDecoder(
                image_feat_dim=rgb_embed_dim,
                semantic_dim=semantic_dim,
                hidden_dim=rgb_dense_hidden_dim,
                use_dpt_fusion=rgb_dpt_fusion,
                dpt_out_channels=rgb_dpt_out_channels,
                patch_size=self.rgb_encoder.patch_size,
            ) if rgb_dense_decoder else None
            # RGB 专用特征适配器：采用 "detached base + gated residual"
            # 形式，保留原有稳定的语义特征底座，同时提供受控的 RGB
            # 梯度回传路径，避免完全 detach 带来的训练僵化。
            self.rgb_feature_adapter = nn.Sequential(
                nn.Linear(dim, dim),
                nn.LayerNorm(dim),
                nn.GELU(),
            )
            nn.init.eye_(self.rgb_feature_adapter[0].weight)
            nn.init.zeros_(self.rgb_feature_adapter[0].bias)
            self.rgb_feature_gate = nn.Parameter(torch.tensor(0.0))
        else:
            self.rgb_encoder = None
            self.color_injector = None
            self.color_propagation = None
            self.color_head = None
            self.dense_color_decoder = None
            self.rgb_feature_adapter = None
            self.rgb_feature_gate = None
        self.sky_model = (
            SkyBackgroundModel(
                resolution=sky_resolution,
                radius=sky_radius,
                feature_dim=dim,
            )
            if self.enable_sky
            else None
        )

    @classmethod
    def from_config(cls, cfg: ModelConfig) -> "GeoRefiner":
        """Construct the model from a strongly typed config."""
        return cls(
            num_classes=cfg.num_classes,
            dim=cfg.dim,
            num_queries=cfg.num_queries,
            semantic_dim=cfg.num_classes,
            use_checkpoint=cfg.use_checkpoint,
            sparse_backend=cfg.sparse_backend,
            sparse_use_unet=cfg.sparse_use_unet,
            attn_backend=cfg.attn_backend,
            attn_fallback=cfg.attn_fallback,
            attn_force_fp32=cfg.attn_force_fp32,
            enable_rgb=cfg.enable_rgb,
            rgb_embed_dim=cfg.rgb_embed_dim,
            rgb_depth=cfg.rgb_depth,
            rgb_num_heads=cfg.rgb_num_heads,
            rgb_patch_embed=cfg.rgb_patch_embed,
            rgb_freeze_backbone=cfg.rgb_freeze_backbone,
            rgb_freeze_attention=cfg.rgb_freeze_attention,
            rgb_pretrained_path=cfg.rgb_pretrained_path,
            vggt_ckpt_path=cfg.vggt_ckpt_path,
            color_chunk_n=cfg.color_chunk_n,
            rgb_dense_decoder=cfg.rgb_dense_decoder,
            rgb_dense_hidden_dim=cfg.rgb_dense_hidden_dim,
            rgb_dpt_fusion=cfg.rgb_dpt_fusion,
            rgb_dpt_out_channels=cfg.rgb_dpt_out_channels,
            rgb_intermediate_layer_idx=cfg.rgb_intermediate_layer_idx,
            query_selection_mode=cfg.query_selection_mode,
            enable_semantic_quota=cfg.enable_semantic_quota,
            quota_warmup_floor_ratio=cfg.quota_warmup_floor_ratio,
            opacity_init_bias=cfg.opacity_init_bias,
            initial_hard_scale_max=cfg.initial_hard_scale_max,
            base_query_ratio=cfg.base_query_ratio,
            rgb_backprop_ratio=cfg.rgb_backprop_ratio,
            prop_delta_max=cfg.prop_delta_max,
            prop_support_floor=cfg.prop_support_floor,
            prop_support_scale=cfg.prop_support_scale,
            proj_footprint_weight=cfg.proj_footprint_weight,
            view_coverage_weight=cfg.view_coverage_weight,
            expected_depth_weight=cfg.expected_depth_weight,
            flat_scale_cap_near=cfg.flat_scale_cap_near,
            flat_scale_cap_far=cfg.flat_scale_cap_far,
            enable_sky=cfg.enable_sky,
            sky_resolution=cfg.sky_resolution,
            sky_radius=cfg.sky_radius,
        )

    def set_rgb_backprop_ratio(self, ratio: float) -> None:
        self.rgb_backprop_ratio = float(max(0.0, min(1.0, ratio)))

    def reset_color_branches(self) -> None:
        """Reset RGB-related branches without exposing internal layer names."""
        if self.color_head is not None:
            for module in self.color_head.modules():
                if isinstance(module, nn.Linear):
                    nn.init.xavier_uniform_(module.weight)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)
            if hasattr(self.color_head, "fusion_mlp") and len(self.color_head.fusion_mlp) > 0:
                last_linear = self.color_head.fusion_mlp[-1]
                if isinstance(last_linear, nn.Linear):
                    nn.init.normal_(last_linear.weight, std=0.01)
                    if last_linear.bias is not None:
                        nn.init.zeros_(last_linear.bias)
            if hasattr(self.color_head, "residual_gate"):
                self.color_head.residual_gate.data.fill_(0.5)

        if self.rgb_feature_adapter is not None:
            first_linear = self.rgb_feature_adapter[0]
            if isinstance(first_linear, nn.Linear):
                nn.init.eye_(first_linear.weight)
                nn.init.zeros_(first_linear.bias)

        if self.rgb_feature_gate is not None:
            self.rgb_feature_gate.data.zero_()

        if self.dense_color_decoder is not None:
            for module in self.dense_color_decoder.modules():
                if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
                    nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)
                elif isinstance(module, nn.LayerNorm):
                    nn.init.ones_(module.weight)
                    nn.init.zeros_(module.bias)
            if hasattr(self.dense_color_decoder, "residual_gate"):
                self.dense_color_decoder.residual_gate.data.zero_()

        if self.sky_model is not None:
            for module in self.sky_model.modules():
                if isinstance(module, nn.Linear):
                    nn.init.xavier_uniform_(module.weight)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)

    @staticmethod
    def _estimate_boundary_prior(
        coords: torch.Tensor,
        sem_ids: torch.Tensor,
    ) -> torch.Tensor:
        """估计体素边界/复杂度先验。

        边界定义:
        - 六邻域不存在体素
        - 或邻居语义类别不同
        二者都会提高边界先验，供 budget/count allocator 使用。
        """
        if coords.numel() == 0:
            return coords.new_zeros((0,), dtype=torch.float32)

        coords_i = coords.int()
        sem_i = sem_ids.int()
        sx = int(coords_i[:, 0].max().item()) + 1
        sy = int(coords_i[:, 1].max().item()) + 1
        sz = int(coords_i[:, 2].max().item()) + 1

        def _pack(xyz: torch.Tensor) -> torch.Tensor:
            x = xyz[:, 0].long()
            y = xyz[:, 1].long()
            z = xyz[:, 2].long()
            return ((z * sy) + y) * sx + x

        base_keys = _pack(coords_i)
        sorted_keys, order = torch.sort(base_keys)
        sem_sorted = sem_i[order]

        prior = coords_i.new_zeros((coords_i.shape[0],), dtype=torch.float32)
        neighbors = (
            (1, 0, 0), (-1, 0, 0),
            (0, 1, 0), (0, -1, 0),
            (0, 0, 1), (0, 0, -1),
        )
        for dx, dy, dz in neighbors:
            nbr = coords_i + coords_i.new_tensor([dx, dy, dz])
            valid = (
                (nbr[:, 0] >= 0) & (nbr[:, 0] < sx) &
                (nbr[:, 1] >= 0) & (nbr[:, 1] < sy) &
                (nbr[:, 2] >= 0) & (nbr[:, 2] < sz)
            )
            nbr_keys = _pack(nbr.clamp_min(0))
            pos = torch.searchsorted(sorted_keys, nbr_keys)
            in_range = pos < sorted_keys.shape[0]
            hit = valid & in_range & (sorted_keys[pos.clamp(max=sorted_keys.shape[0] - 1)] == nbr_keys)

            prior = prior + (~hit).float()
            if hit.any():
                nbr_sem = sem_sorted[pos[hit]]
                prior[hit] = prior[hit] + (nbr_sem != sem_i[hit]).float().to(prior.dtype)

        return (prior / float(len(neighbors))).clamp_(0.0, 1.0)

    def _compute_physical_xyz(
        self,
        raw_outputs: Dict[str, torch.Tensor],
        voxel_coords: torch.Tensor,
    ) -> torch.Tensor:
        """从 raw xyz logits 和体素坐标计算物理坐标（不影响计算图）。"""
        local_offset_unit = torch.sigmoid(raw_outputs["xyz"]) * 2.0 - 1.0
        anchor_offsets = raw_outputs.get("anchor_offsets", None)

        voxel_coords_float = voxel_coords.float()
        ga = self.gaussian_adapter
        centers = (voxel_coords_float + 0.5) * ga.voxel_size + ga.origin.unsqueeze(0)

        if anchor_offsets is not None:
            total_offset = local_offset_unit + anchor_offsets.to(local_offset_unit.dtype)
        else:
            total_offset = local_offset_unit

        phys_xyz = centers.unsqueeze(1) + total_offset * (ga.voxel_size * ga.offset_scale)
        return phys_xyz

    def _compute_voxel_centers(self, voxel_coords: torch.Tensor) -> torch.Tensor:
        ga = self.gaussian_adapter
        return (voxel_coords.float() + 0.5) * ga.voxel_size + ga.origin.unsqueeze(0)

    def _compute_projection_aware_priors(
        self,
        *,
        coords_decode: torch.Tensor,
        batch_idxs_decode: torch.Tensor | None,
        ref_cameras: torch.Tensor | None,
        ref_intrinsics: torch.Tensor | None,
        ego2global: torch.Tensor | None,
        ref_images: torch.Tensor | None,
        T: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        num_decode = coords_decode.shape[0]
        device = coords_decode.device
        zeros = torch.zeros(num_decode, device=device, dtype=torch.float32)
        if (
            num_decode == 0
            or ref_cameras is None
            or ref_intrinsics is None
            or ref_images is None
            or ego2global is None
            or batch_idxs_decode is None
        ):
            return zeros, zeros, zeros

        centers = self._compute_voxel_centers(coords_decode)
        batch_decode = batch_idxs_decode.long()
        batch_idx = torch.div(batch_decode, max(T, 1), rounding_mode="floor")
        t_idx = torch.remainder(batch_decode, max(T, 1))
        B, V = ref_cameras.shape[:2]
        H, W = ref_images.shape[-2:]
        if B == 0 or V == 0:
            return zeros, zeros, zeros

        points_world = (
            ego2global[batch_idx, t_idx]
            @ F.pad(centers, (0, 1), value=1.0).unsqueeze(-1)
        ).squeeze(-1)[..., :3]
        points_world_h = F.pad(points_world, (0, 1), value=1.0)
        ref_cameras_sel = ref_cameras[batch_idx]
        ref_intrinsics_sel = ref_intrinsics[batch_idx]
        cam_xyz = torch.einsum("nvij,nj->nvi", ref_cameras_sel, points_world_h)[..., :3]
        z = cam_xyz[..., 2]
        xy = cam_xyz[..., :2]
        fx = ref_intrinsics_sel[:, :, 0, 0]
        fy = ref_intrinsics_sel[:, :, 1, 1]
        cx = ref_intrinsics_sel[:, :, 0, 2]
        cy = ref_intrinsics_sel[:, :, 1, 2]
        z_safe = z.clamp(min=1e-3)
        u = fx * (xy[..., 0] / z_safe) + cx
        v = fy * (xy[..., 1] / z_safe) + cy
        visible = (
            (z > 1e-3)
            & (u >= 0.0)
            & (u <= float(W - 1))
            & (v >= 0.0)
            & (v <= float(H - 1))
        )
        visible_f = visible.float()

        footprint_x = (fx * self.gaussian_adapter.voxel_size / z_safe) / max(float(W), 1.0)
        footprint_y = (fy * self.gaussian_adapter.voxel_size / z_safe) / max(float(H), 1.0)
        footprint = torch.maximum(footprint_x, footprint_y) * visible_f
        proj_footprint_prior = footprint.max(dim=1).values.clamp(0.0, 1.0)

        view_coverage_prior = visible_f.mean(dim=1).clamp(0.0, 1.0)

        depth_candidates = torch.where(visible, z, z.new_full(z.shape, float("inf")))
        expected_depth = depth_candidates.min(dim=1).values
        valid_depth = torch.isfinite(expected_depth)
        expected_depth_f32 = expected_depth.float()
        depth_norm = torch.zeros_like(expected_depth_f32)
        if valid_depth.any():
            near_depth = expected_depth_f32.new_tensor(2.0)
            far_depth = expected_depth_f32.new_tensor(80.0)
            log_depth = torch.log(expected_depth_f32[valid_depth].clamp(min=near_depth))
            log_near = torch.log(near_depth)
            log_far = torch.log(far_depth)
            depth_norm[valid_depth] = (
                (log_depth - log_near) / (log_far - log_near)
            ).clamp(0.0, 1.0)
        depth_norm = depth_norm.to(expected_depth.dtype)
        return proj_footprint_prior, view_coverage_prior, depth_norm

    def forward(
        self,
        sem_ids: torch.Tensor,
        coords: torch.Tensor,
        bev_map: torch.Tensor,
        batch_idxs: Optional[torch.Tensor] = None,
        decode_mask: Optional[torch.Tensor] = None,
        # RGB 相关参数
        ref_images: Optional[torch.Tensor] = None,
        ref_cameras: Optional[torch.Tensor] = None,
        ref_intrinsics: Optional[torch.Tensor] = None,
        ref_sky_masks: Optional[torch.Tensor] = None,
        ego2global: Optional[torch.Tensor] = None,
        T: int = 1,
        precomputed_img_feat: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """前向传播。

        Args:
            sem_ids: 语义标签 [N]，整数索引。
            coords: 体素坐标 [N, 3]，整数索引 (X, Y, Z)。
            bev_map: BEV 语义图 [B, C, H, W]。
            batch_idxs: 批次索引 [N]（可选）。
            decode_mask: bool 掩码 [N]（可选）。
            ref_images: [B, 6, 3, H, W] 首帧多视角 RGB（可选）。
            ref_cameras: [B, 6, 4, 4] 首帧 w2c 矩阵（可选）。
            ref_intrinsics: [B, 6, 4, 4] 首帧内参 4x4（可选）。
            ref_sky_masks: [B, 6, H, W] 首帧多视角 sky mask（可选）。
            ego2global: [B, T, 4, 4] 各帧 ego→global 变换（可选）。
            T: 每个 batch 的帧数。
            precomputed_img_feat: [B, 6, H_p, W_p, C] 预计算 RGB 特征（可选）。
                传入时跳过 rgb_encoder 前向，节省 ~3 GB 峰值显存。
                参考 Feature 3DGS (CVPR 2024) 离线特征预提取策略。

        Returns:
            包含原始 logits 的字典。
        """
        assert bev_map is not None, (
            "GeoRefiner requires bev_map because SparseEncoder(use_unet=True) "
            "needs Deep Fusion."
        )
        N = sem_ids.shape[0]
        device = sem_ids.device
        num_cls = self.num_classes

        # ---- 1. 语义嵌入 ----
        sem_emb = self.sem_embedding(sem_ids)

        occ_onehot = F.one_hot(
            sem_ids.clamp(0, num_cls - 1), num_classes=num_cls,
        ).float()

        # ---- 2. BEV 特征编码 ----
        bev_feats = self.bev_encoder(bev_map)

        # ---- 3. SparseEncoder ----
        with torch.amp.autocast("cuda", enabled=False):
            context_feats = self.sparse_encoder(
                features=sem_emb.float(),
                coords=coords,
                batch_idxs=batch_idxs,
                bev_feats=bev_feats.float(),
            )

        # ---- 4. 可选的 decode_mask ----
        if decode_mask is not None:
            context_feats_decode = context_feats[decode_mask]
            coords_decode = coords[decode_mask]
            sem_decode = sem_ids[decode_mask]
            sem_emb_dec = sem_emb[decode_mask]
            occ_onehot_dec = occ_onehot[decode_mask]
            batch_idxs_decode = batch_idxs[decode_mask] if batch_idxs is not None else None
        else:
            context_feats_decode = context_feats
            coords_decode = coords
            sem_decode = sem_ids
            sem_emb_dec = sem_emb
            occ_onehot_dec = occ_onehot
            batch_idxs_decode = batch_idxs

        # ---- 跳跃连接 ----
        memory = context_feats_decode.unsqueeze(1)
        memory = memory + sem_emb_dec.unsqueeze(1)

        # ---- 5. BudgetAwareGaussianDecoder（budget/count + importance 内生）----
        voxel_size = float(self.gaussian_adapter.voxel_size)
        origin_xy = self.gaussian_adapter.origin[:2].to(coords_decode.dtype)
        centers_xy = (
            coords_decode[:, :2].to(coords_decode.dtype) + 0.5
        ) * voxel_size + origin_xy
        radius = torch.linalg.norm(centers_xy, dim=-1)
        boundary_prior = self._estimate_boundary_prior(coords_decode, sem_decode)
        (
            proj_footprint_prior,
            view_coverage_prior,
            expected_depth_prior,
        ) = self._compute_projection_aware_priors(
            coords_decode=coords_decode,
            batch_idxs_decode=batch_idxs_decode,
            ref_cameras=ref_cameras,
            ref_intrinsics=ref_intrinsics,
            ego2global=ego2global,
            ref_images=ref_images,
            T=T,
        )

        out_feats, decode_meta = self.transformer(
            memory=memory,
            sem_onehot=occ_onehot_dec,
            radius=radius,
            boundary_prior=boundary_prior,
            proj_footprint_prior=proj_footprint_prior,
            view_coverage_prior=view_coverage_prior,
            expected_depth_prior=expected_depth_prior,
            device=device,
        )

        # ---- 6. 输出头 ----
        raw_outputs = self.heads(
            features=out_feats, memory=memory,
        )

        sem_prior = self.occ_sem_shortcut(occ_onehot_dec).unsqueeze(1)
        raw_outputs["sem"] = sem_prior + raw_outputs["sem"]

        # ---- 6.1 Decoder meta ----
        N_decode = context_feats_decode.shape[0]
        raw_outputs["anchor_offsets"] = decode_meta["anchor_offsets"]
        raw_outputs["importance"] = decode_meta["importance"]
        raw_outputs["soft_count_keep"] = decode_meta["soft_count_keep"]
        raw_outputs["complexity_score"] = decode_meta["complexity_score"]
        raw_outputs["keep_ratio"] = decode_meta["keep_ratio"]
        raw_outputs["boundary_prior"] = boundary_prior.unsqueeze(-1)
        raw_outputs["proj_footprint_prior"] = proj_footprint_prior.unsqueeze(-1)
        raw_outputs["view_coverage_prior"] = view_coverage_prior.unsqueeze(-1)
        raw_outputs["expected_depth_prior"] = expected_depth_prior.unsqueeze(-1)
        raw_outputs["decode_coords"] = coords_decode
        raw_outputs["decode_sem_ids"] = sem_decode
        pooled_decode_feat = out_feats.mean(dim=1)
        if batch_idxs is not None:
            num_frames = int(batch_idxs.max().item()) + 1
            sky_global_feat = pooled_decode_feat.new_zeros((num_frames, pooled_decode_feat.shape[-1]))
            feat_count = pooled_decode_feat.new_zeros((num_frames, 1))
            if batch_idxs_decode is not None and batch_idxs_decode.numel() > 0:
                frame_index = batch_idxs_decode.long()
                sky_global_feat.index_add_(0, frame_index, pooled_decode_feat)
                feat_count.index_add_(
                    0,
                    frame_index,
                    pooled_decode_feat.new_ones((pooled_decode_feat.shape[0], 1)),
                )
                sky_global_feat = sky_global_feat / feat_count.clamp(min=1.0)
            raw_outputs["sky_global_feat"] = sky_global_feat
        else:
            raw_outputs["sky_global_feat"] = pooled_decode_feat.mean(dim=0, keepdim=True)
        if self.sky_model is not None:
            raw_outputs["sky_template"] = self.sky_model.build_template(
                global_feature=raw_outputs["sky_global_feat"],
            )

        # ---- 7. RGB 颜色注入 ----
        _has_rgb_input = (
            self.rgb_encoder is not None
            and ref_cameras is not None
            and ref_intrinsics is not None
            and (ref_images is not None or precomputed_img_feat is not None)
        )
        if _has_rgb_input:
            _need_intermediate = (
                self.use_dense_color_decoder and self._rgb_dpt_fusion
            )
            if precomputed_img_feat is not None:
                img_feat_2d = precomputed_img_feat
                intermediate_tokens = None
            else:
                img_feat_2d, _, intermediate_tokens = self.rgb_encoder(
                    ref_images,
                    return_backbone_features=False,
                    return_intermediate=_need_intermediate,
                )
                if self.rgb_encoder.fully_frozen:
                    img_feat_2d = img_feat_2d.detach()

            if self.use_dense_color_decoder:
                raw_outputs["rgb_ref_feat_2d"] = img_feat_2d
                if intermediate_tokens is not None:
                    raw_outputs["rgb_ref_feat_layers"] = intermediate_tokens

            with torch.no_grad():
                phys_xyz = self._compute_physical_xyz(raw_outputs, coords_decode)

            if ego2global is None:
                B_img = ref_images.shape[0]
                ego2global_fallback = torch.eye(
                    4, device=device, dtype=ref_images.dtype
                ).unsqueeze(0).unsqueeze(0).expand(B_img, T, -1, -1)
            else:
                ego2global_fallback = ego2global

            _batch_idx_for_rgb = (
                batch_idxs_decode if batch_idxs_decode is not None
                else torch.zeros(N_decode, device=device, dtype=torch.long)
            )

            sampled_rgb, vis_mask = self.color_injector.sample_rgb_and_mask(
                ref_images=ref_images,
                ref_cameras=ref_cameras,
                ref_intrinsics=ref_intrinsics,
                ref_sky_masks=ref_sky_masks,
                voxel_xyz=phys_xyz,
                batch_idxs=_batch_idx_for_rgb,
                ego2global=ego2global_fallback,
                T=T,
            )
            sampled_rgb_pre_prop = sampled_rgb
            sampled_rgb, prior_confidence_mask, propagated_support_mask = self.color_propagation(
                sampled_rgb=sampled_rgb,
                vis_mask=vis_mask,
                coords=coords_decode,
                batch_idxs=_batch_idx_for_rgb,
            )

            # RGB 渐开回传：
            # - phase 1 以 detach 主干为主，只给少量主干回传；
            # - phase 2/3 逐步过渡到直接使用主干特征；
            # - adapter residual 保留，但不再是唯一 RGB 梯度通路。
            rgb_gate = torch.sigmoid(self.rgb_feature_gate)
            adapter_residual = rgb_gate * self.rgb_feature_adapter(out_feats)
            rgb_voxel_feats = (
                (1.0 - self.rgb_backprop_ratio) * out_feats.detach()
                + self.rgb_backprop_ratio * out_feats
                + adapter_residual
            )
            rgb_logits = rgb_voxel_feats.new_empty((N_decode, rgb_voxel_feats.shape[1], 3))
            invisible_query = (vis_mask <= 0.5)
            rgb_aux_summary = {
                "color_chunk_n": torch.tensor(float(self.color_chunk_n), device=device),
                "path_mode": torch.tensor(1.0, device=device),
                "projected_chunk_voxels": torch.tensor(
                    float(min(self.color_chunk_n, N_decode)), device=device,
                ),
                "projected_chunk_queries": torch.tensor(
                    float(rgb_voxel_feats.shape[1]), device=device,
                ),
                "projected_chunk_feat_dim": torch.tensor(
                    float(img_feat_2d.shape[-1]), device=device,
                ),
                "obs_vis_ratio": vis_mask.mean().detach(),
                "prior_conf_mean": prior_confidence_mask.mean().detach(),
                "sampled_rgb_pre_prop_mean": sampled_rgb_pre_prop.mean().detach(),
                "sampled_rgb_post_prop_mean": sampled_rgb.mean().detach(),
                "prior_mix_mean": torch.sigmoid((prior_confidence_mask - 0.6) / 0.1).mean().detach(),
                "free_rgb_ratio": (prior_confidence_mask < 0.6).float().mean().detach(),
            }
            if invisible_query.any():
                rgb_aux_summary["propagated_support_ratio"] = propagated_support_mask[
                    invisible_query
                ].mean().detach()
            else:
                rgb_aux_summary["propagated_support_ratio"] = torch.tensor(0.0, device=device)
            visible_query = ~invisible_query
            if visible_query.any():
                rgb_aux_summary["prior_conf_visible_mean"] = prior_confidence_mask[
                    visible_query
                ].mean().detach()
            else:
                rgb_aux_summary["prior_conf_visible_mean"] = torch.tensor(0.0, device=device)
            if invisible_query.any():
                rgb_aux_summary["prior_conf_invisible_mean"] = prior_confidence_mask[
                    invisible_query
                ].mean().detach()
            else:
                rgb_aux_summary["prior_conf_invisible_mean"] = torch.tensor(0.0, device=device)
            raw_outputs["rgb_aux"] = {
                "visible_query_mask": vis_mask.detach(),
                "prior_confidence": prior_confidence_mask.detach(),
                "propagated_support": propagated_support_mask.detach(),
                "sampled_rgb_pre_prop": sampled_rgb_pre_prop.detach(),
                "sampled_rgb_post_prop": sampled_rgb.detach(),
                "decode_batch_idxs": _batch_idx_for_rgb.detach(),
                "summary": rgb_aux_summary,
            }
            if device.type == "cuda":
                raw_outputs["rgb_aux"]["summary"]["cuda_allocated_before_color_mb"] = torch.tensor(
                    float(torch.cuda.memory_allocated(device) / (1024.0 ** 2)),
                    device=device,
                )
            image_hw = (ref_images.shape[-2], ref_images.shape[-1])
            for start in range(0, N_decode, self.color_chunk_n):
                end = min(start + self.color_chunk_n, N_decode)
                sampled_feat_chunk = self.color_injector.sample_projected_features(
                    ref_cameras=ref_cameras,
                    ref_intrinsics=ref_intrinsics,
                    img_feat_2d=img_feat_2d,
                    ref_sky_masks=ref_sky_masks,
                    voxel_xyz=phys_xyz[start:end],
                    batch_idxs=_batch_idx_for_rgb[start:end],
                    ego2global=ego2global_fallback,
                    image_hw=image_hw,
                    T=T,
                )
                rgb_logits[start:end] = self.color_head(
                    voxel_features=rgb_voxel_feats[start:end],
                    img_features=sampled_feat_chunk,
                    sampled_rgb=sampled_rgb[start:end],
                    obs_visibility_mask=vis_mask[start:end],
                    prior_confidence_mask=prior_confidence_mask[start:end],
                )
                del sampled_feat_chunk
            raw_outputs["rgb"] = rgb_logits
            if device.type == "cuda":
                raw_outputs["rgb_aux"]["summary"]["cuda_allocated_after_color_mb"] = torch.tensor(
                    float(torch.cuda.memory_allocated(device) / (1024.0 ** 2)),
                    device=device,
                )
            del sampled_rgb, sampled_rgb_pre_prop, vis_mask, prior_confidence_mask
            del propagated_support_mask, rgb_voxel_feats, rgb_logits, phys_xyz

        return raw_outputs
