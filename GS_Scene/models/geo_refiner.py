"""主模型入口（组装器）。

[Assembler] Main Entry. Imports & assembles encoder, decoder, heads.
这是组装器，只负责导入和连接各个模块，不包含重逻辑。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, List, Optional

if TYPE_CHECKING:
    from config import ModelConfig

import torch
import torch.nn as nn
import torch.nn.functional as F

from .bev_encoder import BEVFeatureEncoder
from .gaussian_adapter import GaussianAdapter
from .gaussian_count_predictor import GaussianCountPredictor
from .heads import PredictionHeads, SHColorHead
from .sparse_encoder import SparseEncoderSpconv
from .transformer import BudgetAwareGaussianDecoder
from .image_encoder import RGBEncoder, SceneTokenCompressor
from .scene_cross_attention import QuerySceneCrossAttention
from .sky import SkyBackgroundModel


class GeoRefiner(nn.Module):
    """几何细化器主模型（组装器）。

    整合稀疏 CNN 编码器、BEV 编码器、Transformer Decoder、输出头和
    SH 颜色分支，构成完整的模型架构。预测每个体素的 K 个 3D Gaussian。

    颜色方案固定为球谐（SH）：
    - 首帧 RGB → RGBEncoder → SceneTokenCompressor → scene_tokens
    - scene_tokens 通过 SceneCrossAttention 注入 query 特征
    - SHColorHead 输出 sh_dc + sh_rest
    """

    def __init__(
        self,
        num_classes: int = 20,
        dim: int = 128,
        num_queries: int = 24,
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
        sparse_use_unet: bool = True,
        # RGB 模块参数
        enable_rgb: bool = True,
        rgb_pretrained_path: Optional[str] = None,
        vggt_ckpt_path: Optional[str] = None,
        query_selection_mode: str = "budget_st",
        enable_semantic_quota: bool = True,
        quota_warmup_floor_ratio: float = 0.70,
        opacity_init_bias: float = -0.3,
        initial_hard_scale_max: float = 0.28,
        base_query_ratio: float = 0.25,
        rgb_backprop_ratio: float = 0.0,
        proj_footprint_weight: float = 1.0,
        view_coverage_weight: float = 1.0,
        expected_depth_weight: float = 1.0,
        flat_scale_cap_near: float = 0.04,
        flat_scale_cap_far: float = 0.08,
        enable_sky: bool = True,
        sky_resolution: int = 96,
        sky_radius: float = 80.0,
        dyn_head_hidden: int = 64,
        num_bottleneck_blocks: int = 3,
        bottleneck_mid_c: Optional[int] = None,
        # Scene-token × gaussian-query 交互式外观解码
        scene_token_num: int = 16,
        scene_token_compressor_layers: int = 2,
        scene_cross_attn_layers: int = 1,
        # Count predictor
        count_predictor_enable: bool = False,
        count_predictor_hidden: int = 64,
        count_predictor_delta_max: float = 0.15,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.dim = dim
        self.num_queries = num_queries
        self.semantic_dim = semantic_dim
        self.enable_rgb = enable_rgb
        self.enable_sky = bool(enable_sky)
        self.enable_semantic_quota = bool(enable_semantic_quota)
        self.quota_warmup_floor_ratio = float(quota_warmup_floor_ratio)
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

        # 2. 稀疏 3D CNN 编码器（spconv 2.x）
        self.sparse_encoder = SparseEncoderSpconv(
            in_channels=dim,
            base_channels=dim,
            num_layers=2,
            use_unet=sparse_use_unet,
            bev_channels=bev_out_channels,
            use_checkpoint=use_checkpoint,
            num_bottleneck_blocks=num_bottleneck_blocks,
            bottleneck_mid_c=bottleneck_mid_c,
        )

        # 3. BEV 特征编码器
        if bev_layers is None:
            bev_layers = [2, 2]
        self.bev_encoder = BEVFeatureEncoder(
            in_channels=bev_in_channels,
            out_channels=bev_out_channels,
            layers=bev_layers,
        )

        # 4. 预算感知高斯解码器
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
            attn_backend="flash",
            attn_fallback="sdpa_math",
            attn_force_fp32=True,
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
            dyn_head_hidden=dyn_head_hidden,
        )

        # 6. Gaussian 适配器（物理层）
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

        # 7. RGB → SH 颜色分支
        if enable_rgb:
            self.rgb_encoder = RGBEncoder(
                pretrained_path=rgb_pretrained_path,
            )
            if vggt_ckpt_path is not None:
                self.rgb_encoder.load_vggt_aggregator(vggt_ckpt_path)
            elif rgb_pretrained_path is not None:
                self.rgb_encoder.load_pretrained_backbone(rgb_pretrained_path)

            self.sh_color_head = SHColorHead(
                dim=dim,
                hidden_dim=max(192, dim + 64),
            )
            self.scene_compressor = SceneTokenCompressor(
                img_dim=self.rgb_encoder.embed_dim,
                dim_out=dim,
                num_tokens=scene_token_num,
                num_heads=min(8, dim // 16),
                num_layers=scene_token_compressor_layers,
            )
            self.scene_cross_attn = QuerySceneCrossAttention(
                dim=dim,
                num_heads=min(8, dim // 16),
                num_layers=scene_cross_attn_layers,
            )
        else:
            self.rgb_encoder = None
            self.sh_color_head = None
            self.scene_compressor = None
            self.scene_cross_attn = None

        # 8. Sky 背景模型
        self.sky_model = (
            SkyBackgroundModel(
                resolution=sky_resolution,
                radius=sky_radius,
                feature_dim=dim,
            )
            if self.enable_sky
            else None
        )

        # 9. Count predictor（可选）
        self.count_predictor_enable = bool(count_predictor_enable)
        self.count_predictor_delta_max = float(count_predictor_delta_max)
        if self.count_predictor_enable:
            self.count_predictor = GaussianCountPredictor(
                voxel_feat_dim=dim,
                max_queries=num_queries,
                hidden=count_predictor_hidden,
                delta_max=self.count_predictor_delta_max,
                n_priors=6,
            )
        else:
            self.count_predictor = None

    @classmethod
    def from_config(cls, cfg: "ModelConfig") -> "GeoRefiner":
        """Construct the model from a strongly typed config."""
        return cls(
            num_classes=cfg.num_classes,
            dim=cfg.dim,
            num_queries=cfg.num_queries,
            semantic_dim=cfg.num_classes,
            use_checkpoint=cfg.use_checkpoint,
            sparse_use_unet=cfg.sparse_use_unet,
            enable_rgb=cfg.enable_rgb,
            rgb_pretrained_path=cfg.rgb_pretrained_path,
            vggt_ckpt_path=cfg.vggt_ckpt_path,
            query_selection_mode=cfg.query_selection_mode,
            enable_semantic_quota=cfg.enable_semantic_quota,
            quota_warmup_floor_ratio=cfg.quota_warmup_floor_ratio,
            opacity_init_bias=cfg.opacity_init_bias,
            initial_hard_scale_max=cfg.initial_hard_scale_max,
            base_query_ratio=cfg.base_query_ratio,
            rgb_backprop_ratio=cfg.rgb_backprop_ratio,
            proj_footprint_weight=cfg.proj_footprint_weight,
            view_coverage_weight=cfg.view_coverage_weight,
            expected_depth_weight=cfg.expected_depth_weight,
            flat_scale_cap_near=cfg.flat_scale_cap_near,
            flat_scale_cap_far=cfg.flat_scale_cap_far,
            enable_sky=cfg.enable_sky,
            sky_resolution=cfg.sky_resolution,
            sky_radius=cfg.sky_radius,
            dyn_head_hidden=cfg.dyn_head_hidden,
            num_bottleneck_blocks=cfg.sparse_bottleneck_blocks,
            bottleneck_mid_c=cfg.sparse_bottleneck_mid_c,
            scene_token_num=cfg.scene_token_num,
            scene_token_compressor_layers=cfg.scene_token_compressor_layers,
            scene_cross_attn_layers=cfg.scene_cross_attn_layers,
            count_predictor_enable=cfg.count_predictor_enable,
            count_predictor_hidden=cfg.count_predictor_hidden,
            count_predictor_delta_max=getattr(cfg, "count_predictor_delta_max", 0.15),
        )

    def set_rgb_backprop_ratio(self, ratio: float) -> None:
        self.rgb_backprop_ratio = float(max(0.0, min(1.0, ratio)))

    def reset_color_branches(self) -> None:
        """Reset SH color branch weights for fine-tuning."""
        if self.scene_cross_attn is not None:
            for attn in self.scene_cross_attn.layers:
                nn.init.zeros_(attn.out_proj.weight)
                nn.init.zeros_(attn.out_proj.bias)
            self.scene_cross_attn.attn_gate.data.fill_(-4.0)
            self.scene_cross_attn.ffn_gate.data.fill_(-4.0)
            for ffn in self.scene_cross_attn.ffns:
                nn.init.zeros_(ffn[-1].weight)
                nn.init.zeros_(ffn[-1].bias)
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

        边界定义: 六邻域不存在体素或邻居语义类别不同。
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
                (nbr[:, 0] >= 0) & (nbr[:, 0] < sx)
                & (nbr[:, 1] >= 0) & (nbr[:, 1] < sy)
                & (nbr[:, 2] >= 0) & (nbr[:, 2] < sz)
            )
            nbr_keys = _pack(nbr.clamp_min(0))
            pos = torch.searchsorted(sorted_keys, nbr_keys)
            in_range = pos < sorted_keys.shape[0]
            hit = valid & in_range & (
                sorted_keys[pos.clamp(max=sorted_keys.shape[0] - 1)] == nbr_keys
            )
            prior = prior + (~hit).float()
            if hit.any():
                nbr_sem = sem_sorted[pos[hit]]
                prior[hit] = prior[hit] + (nbr_sem != sem_i[hit]).float().to(prior.dtype)

        return (prior / float(len(neighbors))).clamp_(0.0, 1.0)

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
            & (u >= 0.0) & (u <= float(W - 1))
            & (v >= 0.0) & (v <= float(H - 1))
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
        ref_images: Optional[torch.Tensor] = None,
        ref_cameras: Optional[torch.Tensor] = None,
        ref_intrinsics: Optional[torch.Tensor] = None,
        ref_sky_masks: Optional[torch.Tensor] = None,
        ego2global: Optional[torch.Tensor] = None,
        T: int = 1,
        precomputed_img_feat: Optional[torch.Tensor] = None,
        count_warmup_alpha: float = 1.0,
    ) -> Dict[str, torch.Tensor]:
        """前向传播。

        Returns:
            包含原始 logits 与 SH 颜色的字典。
        """
        assert bev_map is not None, "GeoRefiner requires bev_map for SparseEncoder."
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
        context_feats = self.sparse_encoder(
            features=sem_emb,
            coords=coords,
            batch_idxs=batch_idxs,
            bev_feats=bev_feats,
        )

        # ---- 4. decode_mask ----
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
        memory = context_feats_decode.unsqueeze(1) + sem_emb_dec.unsqueeze(1)

        # ---- 5. BudgetAwareGaussianDecoder ----
        voxel_size = float(self.gaussian_adapter.voxel_size)
        origin_xy = self.gaussian_adapter.origin[:2].to(coords_decode.dtype)
        centers_xy = (
            coords_decode[:, :2].to(coords_decode.dtype) + 0.5
        ) * voxel_size + origin_xy
        radius = torch.linalg.norm(centers_xy, dim=-1)
        boundary_prior = self._estimate_boundary_prior(coords_decode, sem_decode)
        proj_footprint_prior, view_coverage_prior, expected_depth_prior = (
            self._compute_projection_aware_priors(
                coords_decode=coords_decode,
                batch_idxs_decode=batch_idxs_decode,
                ref_cameras=ref_cameras,
                ref_intrinsics=ref_intrinsics,
                ego2global=ego2global,
                ref_images=ref_images,
                T=T,
            )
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
        raw_outputs = self.heads(features=out_feats, memory=memory)

        sem_prior = self.occ_sem_shortcut(occ_onehot_dec).unsqueeze(1)
        raw_outputs["sem"] = sem_prior + raw_outputs["sem"]

        # ---- 6.1 Decoder meta ----
        N_decode = context_feats_decode.shape[0]
        raw_outputs["anchor_offsets"] = decode_meta["anchor_offsets"]
        raw_outputs["importance"] = decode_meta["importance"]
        raw_outputs["complexity_score"] = decode_meta["complexity_score"]
        raw_outputs["base_keep_ratio"] = decode_meta["base_keep_ratio"]
        raw_outputs["boundary_prior"] = boundary_prior.unsqueeze(-1)
        raw_outputs["proj_footprint_prior"] = proj_footprint_prior.unsqueeze(-1)
        raw_outputs["view_coverage_prior"] = view_coverage_prior.unsqueeze(-1)
        raw_outputs["expected_depth_prior"] = expected_depth_prior.unsqueeze(-1)
        raw_outputs["decode_coords"] = coords_decode
        raw_outputs["decode_sem_ids"] = sem_decode

        # ---- 6.2 Sky global feature ----
        pooled_decode_feat = out_feats.mean(dim=1)
        if batch_idxs is not None:
            num_frames = int(batch_idxs.max().item()) + 1
            sky_global_feat = pooled_decode_feat.new_zeros(
                (num_frames, pooled_decode_feat.shape[-1])
            )
            feat_count = pooled_decode_feat.new_zeros((num_frames, 1))
            if batch_idxs_decode is not None and batch_idxs_decode.numel() > 0:
                frame_index = batch_idxs_decode.long()
                sky_global_feat.index_add_(0, frame_index, pooled_decode_feat)
                feat_count.index_add_(
                    0, frame_index,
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

        # ---- 7. Budget resolver (base + optional delta refiner) ----
        base_keep_ratio = decode_meta["base_keep_ratio"]  # [N, 1]
        keep_ratio = base_keep_ratio
        budget_delta_keep_ratio = None
        if self.count_predictor is not None:
            pooled_feat = out_feats.mean(dim=1)  # [N, dim]
            scalar_priors = torch.cat(
                [
                    base_keep_ratio,
                    decode_meta["complexity_score"],
                    boundary_prior.unsqueeze(-1),
                    proj_footprint_prior.unsqueeze(-1),
                    view_coverage_prior.unsqueeze(-1),
                    expected_depth_prior.unsqueeze(-1),
                ],
                dim=-1,
            )
            budget_delta_keep_ratio = self.count_predictor(
                pooled_feat=pooled_feat,
                scalar_priors=scalar_priors,
                delta_max=self.count_predictor_delta_max,
            )  # [N, 1]
            alpha = float(max(0.0, min(1.0, count_warmup_alpha)))
            keep_ratio = (base_keep_ratio + alpha * budget_delta_keep_ratio).clamp(
                min=1.0 / float(max(self.num_queries, 1)),
                max=1.0,
            )

        # The only discrete budget signal downstream.
        K = int(self.num_queries)
        soft_count_keep = 1.0 + (float(K) - 1.0) * keep_ratio  # [N, 1]
        keep_count_v = soft_count_keep.squeeze(-1).round().long().clamp(1, K)  # [N]

        raw_outputs["keep_ratio"] = keep_ratio
        raw_outputs["keep_count_v"] = keep_count_v
        if budget_delta_keep_ratio is not None:
            raw_outputs["budget_delta_keep_ratio"] = budget_delta_keep_ratio

        # ---- 8. SH 颜色分支 ----
        _has_rgb_input = (
            self.rgb_encoder is not None
            and (ref_images is not None or precomputed_img_feat is not None)
        )
        if _has_rgb_input:
            if precomputed_img_feat is not None:
                img_feat_2d = precomputed_img_feat
            else:
                img_feat_2d, _, _ = self.rgb_encoder(
                    ref_images,
                    return_backbone_features=False,
                    return_intermediate=False,
                )
                if self.rgb_encoder.fully_frozen:
                    img_feat_2d = img_feat_2d.detach()

            scene_tokens = None
            if self.scene_compressor is not None:
                _sc_src = img_feat_2d.detach() if self.rgb_encoder.fully_frozen else img_feat_2d
                scene_tokens = self.scene_compressor(_sc_src)

            if self.sh_color_head is not None:
                _batch_idx_for_sh = (
                    batch_idxs_decode
                    if batch_idxs_decode is not None
                    else torch.zeros(N_decode, device=device, dtype=torch.long)
                )
                scene_batch = (_batch_idx_for_sh // max(T, 1)).long()
                if scene_tokens is not None and self.scene_cross_attn is not None:
                    fused_query = self.scene_cross_attn(
                        out_feats, scene_tokens, scene_batch,
                    )
                else:
                    fused_query = out_feats
                sh_out = self.sh_color_head(fused_query)
                raw_outputs["sh_dc"] = sh_out["sh_dc"]
                raw_outputs["sh_rest"] = sh_out["sh_rest"]
                raw_outputs["rgb_aux"] = {
                    "visible_query_mask": out_feats.new_ones(
                        (N_decode, out_feats.shape[1], 1)
                    ).detach(),
                    "decode_batch_idxs": _batch_idx_for_sh.detach(),
                    "summary": {},
                }

        return raw_outputs
