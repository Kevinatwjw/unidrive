"""体素→高斯 解码器。

[Decoder] Voxel-to-Gaussian Decoder (Query management)
将体素特征解码为 K 个 3D Gaussian 预测的 Transformer 架构。

命名约定:
- VoxelGaussianDecoder: 基础版（固定 K queries，无内生 importance）
- BudgetAwareGaussianDecoder: 预算感知版（集成 complexity-aware budget/count + importance）

Open-source reuse references:
- COTR (deformable attention style / occupancy transformer baseline):
  https://github.com/NotACracker/COTR
- GaussianFormer (gaussian-based occupancy formulation):
  https://github.com/huang-yh/GaussianFormer
- LightGaussian (importance-aware pruning/compression inspiration):
  https://github.com/VITA-Group/LightGaussian
"""

import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from mmengine.model import BaseModule
try:
    from mmcv.cnn import xavier_init
except ImportError:
    xavier_init = None
from mmcv.ops.multi_scale_deform_attn import MultiScaleDeformableAttention
from .blocks import SinusoidalPositionalEncoding
try:
    from flash_attn import flash_attn_func
except Exception:
    flash_attn_func = None
try:
    from torch.nn.attention import sdpa_kernel as new_sdpa_kernel_ctx, SDPBackend
except Exception:
    new_sdpa_kernel_ctx = None
    SDPBackend = None


class MultiheadAttentionSwitch(nn.Module):
    """可切换注意力后端（custom / sdpa / sdpa_math / flash）并支持 fallback。"""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.1,
        backend: str = "flash",
        fallback: str = "sdpa_math",
        force_fp32: bool = True,
    ) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim={embed_dim} must be divisible by num_heads={num_heads}")
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.dropout = float(dropout)
        self.backend = backend
        self.fallback = fallback
        self.force_fp32 = force_fp32

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def _shape_qkv(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        return x.view(b, n, self.num_heads, self.head_dim).transpose(1, 2).contiguous()  # [B,H,N,D]

    def _custom_attention(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        # q/k/v: [B,H,N,D]
        attn = (q * self.scale) @ k.transpose(-2, -1)
        attn = attn.softmax(dim=-1)
        if self.training and self.dropout > 0:
            attn = F.dropout(attn, p=self.dropout)
        out = attn @ v
        return out

    def _sdpa_attention(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, math_only: bool) -> torch.Tensor:
        if math_only:
            if new_sdpa_kernel_ctx is not None and SDPBackend is not None:
                with new_sdpa_kernel_ctx(backends=[SDPBackend.MATH]):
                    return F.scaled_dot_product_attention(
                        q, k, v, dropout_p=(self.dropout if self.training else 0.0),
                    )
            with torch.backends.cuda.sdp_kernel(
                enable_flash=False, enable_mem_efficient=False, enable_math=True
            ):
                return F.scaled_dot_product_attention(
                    q, k, v, dropout_p=(self.dropout if self.training else 0.0),
                )
        return F.scaled_dot_product_attention(
            q, k, v, dropout_p=(self.dropout if self.training else 0.0),
        )

    def _flash_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        preferred_dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        """flash-attn 要求 fp16 或 bf16 输入。

        ``preferred_dtype`` 由 ``forward`` 传入（来自原始 query dtype）:
        - 若已是 fp16/bf16 则直接使用；
        - 若是 fp32（通常因 force_fp32 提升），则转为 preferred_dtype（bf16
          优先，避免 bf16 训练时错误截断到 fp16 的精度损失）。
        """
        if flash_attn_func is None:
            raise RuntimeError("flash_attn is not installed.")
        _FLASH_DTYPES = (torch.float16, torch.bfloat16)
        # flash-attn expects [B, N, H, D]
        qf = q.transpose(1, 2).contiguous()
        kf = k.transpose(1, 2).contiguous()
        vf = v.transpose(1, 2).contiguous()
        if qf.dtype not in _FLASH_DTYPES:
            cast_dtype = preferred_dtype if preferred_dtype in _FLASH_DTYPES else torch.bfloat16
            qf = qf.to(cast_dtype)
            kf = kf.to(cast_dtype)
            vf = vf.to(cast_dtype)
        out = flash_attn_func(
            qf, kf, vf,
            dropout_p=(self.dropout if self.training else 0.0),
            softmax_scale=self.scale,
            causal=False,
        )  # [B,N,H,D]
        return out.transpose(1, 2).contiguous()  # [B,H,N,D]

    def _apply_backend(self, backend: str, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        if backend == "custom":
            return self._custom_attention(q, k, v)
        if backend == "sdpa":
            return self._sdpa_attention(q, k, v, math_only=False)
        if backend == "sdpa_math":
            return self._sdpa_attention(q, k, v, math_only=True)
        if backend == "flash":
            return self._flash_attention(q, k, v)
        raise ValueError(f"Unsupported attention backend: {backend}")

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        # 记录输入 dtype，用于:
        # 1. flash-attn 降精度时选择正确的 half 类型（bf16 vs fp16）；
        # 2. out_proj 前恢复到原始 dtype，防止 Half/Float matmul 错误。
        input_dtype = query.dtype

        q = self._shape_qkv(self.q_proj(query))
        k = self._shape_qkv(self.k_proj(key))
        v = self._shape_qkv(self.v_proj(value))

        # force_fp32 仅对 sdpa_math 有意义（精确 softmax），flash 后端自身
        # 不支持 fp32，强制升精度只会导致 fp32→fp16 截断，应跳过。
        if self.force_fp32 and self.backend not in ("flash",):
            q = q.float()
            k = k.float()
            v = v.float()

        try:
            if self.backend == "flash":
                out = self._flash_attention(q, k, v, preferred_dtype=input_dtype)
            else:
                out = self._apply_backend(self.backend, q, k, v)
        except RuntimeError:
            if self.fallback == "none":
                raise
            if self.fallback == "flash":
                out = self._flash_attention(q, k, v, preferred_dtype=input_dtype)
            else:
                out = self._apply_backend(self.fallback, q, k, v)

        out = out.transpose(1, 2).contiguous().view(query.shape[0], query.shape[1], self.embed_dim)
        # 统一恢复到原始输入 dtype，防止 flash/sdpa 内部类型转换
        # 导致后续 out_proj (Linear) 出现 Half/Float matmul 错误。
        if out.dtype != input_dtype:
            out = out.to(input_dtype)
        out = self.out_proj(out)
        return out


class TransformerDecoderLayerSwitch(nn.Module):
    """可控注意力后端的 DecoderLayer（替代 nn.TransformerDecoderLayer）。"""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        attn_backend: str = "flash",
        attn_fallback: str = "sdpa_math",
        attn_force_fp32: bool = True,
    ) -> None:
        super().__init__()
        self.self_attn = MultiheadAttentionSwitch(
            embed_dim=d_model,
            num_heads=nhead,
            dropout=dropout,
            backend=attn_backend,
            fallback=attn_fallback,
            force_fp32=attn_force_fp32,
        )
        self.cross_attn = MultiheadAttentionSwitch(
            embed_dim=d_model,
            num_heads=nhead,
            dropout=dropout,
            backend=attn_backend,
            fallback=attn_fallback,
            force_fp32=attn_force_fp32,
        )
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.dropout = nn.Dropout(dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.activation = nn.GELU()

    def forward(self, tgt: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        x = tgt
        x = x + self.dropout1(self.self_attn(x, x, x))
        x = self.norm1(x)
        x = x + self.dropout2(self.cross_attn(x, memory, memory))
        x = self.norm2(x)
        ff = self.linear2(self.dropout(self.activation(self.linear1(x))))
        x = x + self.dropout3(ff)
        x = self.norm3(x)
        return x


def _build_canonical_anchors(num_queries: int) -> torch.Tensor:
    """根据 num_queries 在 [-0.25, 0.25]^3 内生成规范锚点 [K, 3]。"""
    if num_queries == 8:
        pts = []
        for x in [-0.25, 0.25]:
            for y in [-0.25, 0.25]:
                for z in [-0.25, 0.25]:
                    pts.append([x, y, z])
        return torch.tensor(pts, dtype=torch.float32)
    n = max(2, math.ceil(num_queries ** (1.0 / 3.0)))
    grid = torch.linspace(-0.25, 0.25, n)
    x, y, z = torch.meshgrid(grid, grid, grid, indexing="ij")
    pts = torch.stack([x.flatten(), y.flatten(), z.flatten()], dim=-1)
    if pts.shape[0] >= num_queries:
        indices = torch.linspace(0, pts.shape[0] - 1, num_queries).long()
        return pts[indices].clone()
    repeat = (num_queries + pts.shape[0] - 1) // pts.shape[0]
    return pts.repeat(repeat, 1)[:num_queries].clone()


def _logit_from_prob(prob: float) -> float:
    p = min(max(float(prob), 1e-4), 1.0 - 1e-4)
    return math.log(p / (1.0 - p))


def _inverse_softplus(value: float) -> float:
    v = max(float(value), 1e-6)
    return math.log(math.expm1(v))


class SemanticQuotaNetwork(nn.Module):
    """Learn a semantic-conditioned keep ratio with a small residual correction."""

    HIDDEN_DIM = 128
    KEEP_MIN_RATIO = 0.20
    KEEP_MAX_RATIO = 0.80
    KEEP_DELTA_LIMIT = 0.08
    KEEP_INIT_RATIO = 0.60

    def __init__(self, cond_dim: int, num_classes: int) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.class_keep_logits = nn.Parameter(
            torch.full((num_classes,), _logit_from_prob(self.KEEP_INIT_RATIO))
        )
        self.quota_residual_mlp = nn.Sequential(
            nn.Linear(cond_dim, self.HIDDEN_DIM),
            nn.GELU(),
            nn.LayerNorm(self.HIDDEN_DIM),
            nn.Linear(self.HIDDEN_DIM, self.HIDDEN_DIM),
            nn.GELU(),
            nn.Linear(self.HIDDEN_DIM, 1),
        )
        nn.init.zeros_(self.quota_residual_mlp[-1].weight)
        nn.init.zeros_(self.quota_residual_mlp[-1].bias)

    def forward(
        self,
        cond_input: torch.Tensor,
        sem_onehot: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        if sem_onehot.shape[-1] != self.num_classes:
            raise ValueError(
                f"Expected sem_onehot last dim {self.num_classes}, got {sem_onehot.shape[-1]}"
            )

        base_keep_logit = sem_onehot @ self.class_keep_logits.unsqueeze(-1)
        base_keep = torch.sigmoid(base_keep_logit)

        residual = self.quota_residual_mlp(cond_input)
        delta_keep = torch.tanh(residual[:, :1]) * self.KEEP_DELTA_LIMIT

        keep_ratio = (base_keep + delta_keep).clamp(
            self.KEEP_MIN_RATIO, self.KEEP_MAX_RATIO
        )

        return {
            "keep_ratio": keep_ratio,
        }


class VoxelGaussianDecoder(nn.Module):
    """体素→高斯 基础解码器。

    将体素特征解码为固定 K 个 Gaussian 预测，使用 Transformer Decoder 架构。
    不包含内生 importance 预测。
    """

    _build_canonical_anchors = staticmethod(_build_canonical_anchors)

    def __init__(
        self,
        dim: int = 128,
        num_queries: int = 16,
        num_layers: int = 2,
        nhead: int = 8,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        anchor_pe_scale: float = 4.0,
        use_checkpoint: bool = False,
        attn_backend: str = "flash",
        attn_fallback: str = "sdpa_math",
        attn_force_fp32: bool = True,
    ) -> None:
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.dim = dim
        self.num_queries = num_queries
        self.anchor_pe_scale = float(anchor_pe_scale)

        self.decoder_layers = nn.ModuleList([
            TransformerDecoderLayerSwitch(
                d_model=dim, nhead=nhead,
                dim_feedforward=dim_feedforward, dropout=dropout,
                attn_backend=attn_backend, attn_fallback=attn_fallback,
                attn_force_fp32=attn_force_fp32,
            )
            for _ in range(num_layers)
        ])

        self.pe_encoder = SinusoidalPositionalEncoding(input_dim=3, num_freqs=10)
        self.anchor_encoder = nn.Sequential(
            nn.Linear(self.pe_encoder.out_dim, dim),
            nn.LayerNorm(dim), nn.ReLU(), nn.Linear(dim, dim),
        )
        canonical_anchors = _build_canonical_anchors(num_queries)
        self.register_buffer("canonical_anchors", canonical_anchors)
        self.query_residual = nn.Parameter(torch.randn(1, num_queries, dim) * 0.01)

    def forward(
        self, memory: torch.Tensor, device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        if device is None:
            device = memory.device
        N = memory.shape[0]
        raw_anchors = self.canonical_anchors.to(device=device)
        pe_in = raw_anchors * self.anchor_pe_scale
        pe_feats = self.pe_encoder(pe_in)
        anchor_embed = self.anchor_encoder(pe_feats)
        query = anchor_embed.unsqueeze(0).expand(N, -1, -1) + self.query_residual
        out = query
        for layer in self.decoder_layers:
            if self.use_checkpoint and self.training:
                out = checkpoint(layer, out, memory, use_reentrant=False)
            else:
                out = layer(out, memory)
        return out


class BudgetAwareGaussianDecoder(nn.Module):
    """预算感知体素→高斯解码器。

    采用固定 K 个 candidate queries 的方案：
    1. semantic quota 只预测 keep_ratio / soft_count_keep；
    2. decoder 始终输出固定数量 queries；
    3. 最终只预测一个 query-level absolute importance；
    4. 训练软权重直接使用 importance，推理再做 top-k 裁剪。
    """

    def __init__(
        self,
        dim: int = 128,
        max_queries: int = 24,
        num_classes: int = 20,
        num_layers: int = 2,
        nhead: int = 8,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        anchor_pe_scale: float = 4.0,
        use_checkpoint: bool = False,
        attn_backend: str = "flash",
        attn_fallback: str = "sdpa_math",
        attn_force_fp32: bool = True,
        enable_semantic_quota: bool = True,
        proj_footprint_weight: float = 1.0,
        view_coverage_weight: float = 1.0,
        expected_depth_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.dim = dim
        self.max_queries = max_queries
        self.num_queries = max_queries
        self.num_classes = num_classes
        self.anchor_pe_scale = float(anchor_pe_scale)
        self.enable_semantic_quota = bool(enable_semantic_quota)
        self.proj_footprint_weight = float(proj_footprint_weight)
        self.view_coverage_weight = float(view_coverage_weight)
        self.expected_depth_weight = float(expected_depth_weight)

        cond_dim = dim + num_classes + 7

        # ---- Semantic quota / Complexity Predictors ----
        self.semantic_quota = SemanticQuotaNetwork(cond_dim=cond_dim, num_classes=num_classes)
        self.complexity_predictor = nn.Sequential(
            nn.Linear(cond_dim, 128),
            nn.GELU(),
            nn.LayerNorm(128),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

        # ---- Decoder Layers ----
        self.decoder_layers = nn.ModuleList([
            TransformerDecoderLayerSwitch(
                d_model=dim, nhead=nhead,
                dim_feedforward=dim_feedforward, dropout=dropout,
                attn_backend=attn_backend, attn_fallback=attn_fallback,
                attn_force_fp32=attn_force_fp32,
            )
            for _ in range(num_layers)
        ])

        # ---- Final Importance Head ----
        self.importance_head = nn.Sequential(
            nn.Linear(dim + 6, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        nn.init.constant_(self.importance_head[-1].bias, 0.0)

        # ---- Query Initialization (distribution-aware) ----
        self.pe_encoder = SinusoidalPositionalEncoding(input_dim=3, num_freqs=10)
        self.anchor_encoder = nn.Sequential(
            nn.Linear(self.pe_encoder.out_dim, dim),
            nn.LayerNorm(dim), nn.ReLU(), nn.Linear(dim, dim),
        )
        self.anchor_condition = nn.Sequential(
            nn.Linear(cond_dim + 2, 128),
            nn.GELU(),
            nn.LayerNorm(128),
            nn.Linear(128, 128),
            nn.GELU(),
        )
        self.anchor_delta_head = nn.Linear(128, max_queries * 3)
        self.anchor_spread_head = nn.Linear(128, 3)
        self.query_bias_head = nn.Linear(128, max_queries * dim)
        canonical_anchors = _build_canonical_anchors(max_queries)
        self.register_buffer("canonical_anchors", canonical_anchors)
        self.query_residual = nn.Parameter(torch.randn(1, max_queries, dim) * 0.01)

    def _compute_condition(
        self,
        memory: torch.Tensor,
        sem_onehot: torch.Tensor,
        radius: torch.Tensor,
        boundary_prior: Optional[torch.Tensor],
        proj_footprint_prior: Optional[torch.Tensor],
        view_coverage_prior: Optional[torch.Tensor],
        expected_depth_prior: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """构造 budget / init 共享条件向量。"""
        mem_flat = memory.squeeze(1)
        feat_norm = torch.linalg.norm(mem_flat, dim=-1, keepdim=True) / math.sqrt(self.dim)
        feat_var = mem_flat.var(dim=-1, unbiased=False, keepdim=True)
        radius_norm = (radius / 50.0).unsqueeze(-1)
        if boundary_prior is None:
            boundary_prior = torch.zeros_like(radius_norm)
        else:
            boundary_prior = boundary_prior.unsqueeze(-1).to(mem_flat.dtype)
        if proj_footprint_prior is None:
            proj_footprint_prior = torch.zeros_like(radius_norm)
        else:
            proj_footprint_prior = proj_footprint_prior.unsqueeze(-1).to(mem_flat.dtype)
        if view_coverage_prior is None:
            view_coverage_prior = torch.zeros_like(radius_norm)
        else:
            view_coverage_prior = view_coverage_prior.unsqueeze(-1).to(mem_flat.dtype)
        if expected_depth_prior is None:
            expected_depth_prior = torch.zeros_like(radius_norm)
        else:
            expected_depth_prior = expected_depth_prior.unsqueeze(-1).to(mem_flat.dtype)

        cond_input = torch.cat(
            [
                mem_flat,
                sem_onehot,
                radius_norm,
                boundary_prior,
                proj_footprint_prior * self.proj_footprint_weight,
                view_coverage_prior * self.view_coverage_weight,
                expected_depth_prior * self.expected_depth_weight,
                feat_norm,
                feat_var,
            ],
            dim=-1,
        )
        return (
            cond_input,
            radius_norm,
            boundary_prior,
            proj_footprint_prior,
            view_coverage_prior,
            expected_depth_prior,
        )

    def forward(
        self,
        memory: torch.Tensor,
        sem_onehot: torch.Tensor,
        radius: torch.Tensor,
        boundary_prior: Optional[torch.Tensor] = None,
        proj_footprint_prior: Optional[torch.Tensor] = None,
        view_coverage_prior: Optional[torch.Tensor] = None,
        expected_depth_prior: Optional[torch.Tensor] = None,
        device: Optional[torch.device] = None,
    ) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Args:
            memory:     [N, 1, dim] 体素特征（SparseEncoder + sem_emb skip）
            sem_onehot: [N, num_classes] 语义 one-hot
            radius:     [N] 到原点的 XY 距离（米）
            boundary_prior: [N] 边界/语义不连续先验
            proj_footprint_prior: [N] 成像占比先验
            view_coverage_prior: [N] 多视角观测覆盖先验
            expected_depth_prior: [N] 稳健深度先验，近=0，远=1

        Returns:
            features:   [N, K, dim]   Transformer 解码特征
            meta: 解码元信息（importance / keep_ratio / soft_count_keep / anchor_offsets）
        """
        if device is None:
            device = memory.device
        N = memory.shape[0]
        K = self.max_queries

        # ---- 1. Budget / Complexity ----
        (
            cond_input,
            radius_norm,
            boundary_prior_t,
            proj_footprint_t,
            view_coverage_t,
            expected_depth_t,
        ) = self._compute_condition(
            memory=memory,
            sem_onehot=sem_onehot,
            radius=radius,
            boundary_prior=boundary_prior,
            proj_footprint_prior=proj_footprint_prior,
            view_coverage_prior=view_coverage_prior,
            expected_depth_prior=expected_depth_prior,
        )
        if self.enable_semantic_quota:
            quota_meta = self.semantic_quota(cond_input=cond_input, sem_onehot=sem_onehot)
        else:
            quota_meta = {
                "keep_ratio": cond_input.new_full(
                    (N, 1), SemanticQuotaNetwork.KEEP_INIT_RATIO
                ),
            }
        complexity_score = torch.sigmoid(self.complexity_predictor(cond_input))  # [N,1]
        depth_near_t = 1.0 - expected_depth_t
        budget_prior = torch.clamp(
            0.55 * proj_footprint_t
            + 0.30 * view_coverage_t
            + 0.15 * depth_near_t,
            0.0,
            1.0,
        )
        keep_ratio = torch.clamp(0.65 * quota_meta["keep_ratio"] + 0.35 * budget_prior, 0.05, 1.0)
        soft_count_keep = 1.0 + (K - 1.0) * keep_ratio  # [N,1]

        # ---- 2. Distribution-aware Query Initialization ----
        raw_anchors = self.canonical_anchors.to(device=device).unsqueeze(0).expand(N, -1, -1)
        init_cond = torch.cat([cond_input, keep_ratio, complexity_score], dim=-1)
        init_feat = self.anchor_condition(init_cond)
        anchor_delta = torch.tanh(self.anchor_delta_head(init_feat)).view(N, K, 3) * 0.35
        anchor_spread = 1.0 + 0.35 * torch.tanh(self.anchor_spread_head(init_feat)).view(N, 1, 3)
        complexity_spread = 0.85 + 0.45 * complexity_score.unsqueeze(-1)
        boundary_spread = 0.90 + 0.25 * boundary_prior_t.unsqueeze(-1)
        depth_spread = 0.75 + 0.55 * expected_depth_t.unsqueeze(-1)
        footprint_shrink = 0.80 + 0.35 * (1.0 - proj_footprint_t).unsqueeze(-1)
        spread = anchor_spread * complexity_spread * boundary_spread * depth_spread * footprint_shrink
        anchor_offsets = torch.clamp(raw_anchors * spread + anchor_delta, min=-0.48, max=0.48)
        pe_in = anchor_offsets * self.anchor_pe_scale
        pe_feats = self.pe_encoder(pe_in.reshape(N * K, 3)).reshape(N, K, -1)
        anchor_embed = self.anchor_encoder(pe_feats)
        query_bias = self.query_bias_head(init_feat).view(N, K, self.dim)
        query = anchor_embed + query_bias + self.query_residual

        # ---- 3. Decode with Budget-aware Importance ----
        out = query
        keep_exp = keep_ratio.unsqueeze(1).expand(-1, K, -1)
        complexity_exp = complexity_score.unsqueeze(1).expand(-1, K, -1)
        boundary_exp = boundary_prior_t.unsqueeze(1).expand(-1, K, -1)
        footprint_exp = proj_footprint_t.unsqueeze(1).expand(-1, K, -1)
        coverage_exp = view_coverage_t.unsqueeze(1).expand(-1, K, -1)
        depth_exp = expected_depth_t.unsqueeze(1).expand(-1, K, -1)

        for layer in self.decoder_layers:
            if self.use_checkpoint and self.training:
                out = checkpoint(layer, out, memory, use_reentrant=False)
            else:
                out = layer(out, memory)

        imp_input = torch.cat(
            [out, keep_exp, complexity_exp, boundary_exp, footprint_exp, coverage_exp, depth_exp],
            dim=-1,
        )
        importance = torch.sigmoid(self.importance_head(imp_input))

        meta = {
            "importance": importance,
            "keep_ratio": keep_ratio,
            "soft_count_keep": soft_count_keep,
            "anchor_offsets": anchor_offsets,
            "complexity_score": complexity_score,
        }
        return out, meta


# ============================================================================
# [预埋] Single-View Deep Fusion Attention
# 复用自: COTR (spatial_cross_attention.py)
# 适配: 简化为单视图 (num_cams=1)，用于 BEV 特征融合
# ============================================================================


class SpatialCrossAttention(BaseModule):
    """单视图空间交叉注意力（用于 BEV 与体素特征的 Deep Fusion）。

    将单张 BEV 特征图视为 1 个“虚拟相机”，体素 Query 在该图上做可变形注意力采样。
    """

    def __init__(
        self,
        embed_dims: int = 128,
        num_heads: int = 8,
        num_points: int = 4,
        num_levels: int = 1,
        dropout: float = 0.1,
        init_cfg: Optional[dict] = None,
    ) -> None:
        """初始化单视图空间交叉注意力。

        Args:
            embed_dims: 嵌入维度，需被 num_heads 整除。
            num_heads: 注意力头数。
            num_points: 每个体素在 BEV 上采样的点数。
            num_levels: 特征层数，BEV 单尺度固定为 1。
            dropout: Dropout 比率。
            init_cfg: mmengine BaseModule 初始化配置。
        """
        super().__init__(init_cfg=init_cfg)
        if MultiScaleDeformableAttention is None:
            raise ImportError(
                "mmcv.ops.multi_scale_deform_attn.MultiScaleDeformableAttention is required "
                "for SpatialCrossAttention. Install mmcv with ops."
            )
        self.embed_dims = embed_dims
        self.dropout = nn.Dropout(dropout)

        self.deformable_attention = MultiScaleDeformableAttention(
            embed_dims=embed_dims,
            num_heads=num_heads,
            num_levels=num_levels,
            num_points=num_points,
            batch_first=True,
            dropout=dropout,
        )
        self.output_proj = nn.Linear(embed_dims, embed_dims)
        self._init_weights()

    def _init_weights(self) -> None:
        if xavier_init is not None:
            xavier_init(self.output_proj, distribution="uniform", bias=0.0)
        else:
            nn.init.xavier_uniform_(self.output_proj.weight)
            if self.output_proj.bias is not None:
                nn.init.zeros_(self.output_proj.bias)

    def forward(
        self,
        query: torch.Tensor,
        value: torch.Tensor,
        reference_points: torch.Tensor,
        spatial_shapes: torch.Tensor,
        level_start_index: torch.Tensor,
        identity: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """前向传播。

        Args:
            query: [B, Num_Voxels, C] 稀疏体素特征（Query）。
            value: [B, Num_Pixels, C] BEV 特征（Flatten 后）。
            reference_points: [B, Num_Voxels, num_levels, 2] 归一化坐标 (0~1)。
            spatial_shapes: [num_levels, 2] 每层 (H, W)。
            level_start_index: [num_levels] 每层起始索引。
            identity: 残差输入，默认用 query。

        Returns:
            [B, Num_Voxels, C] 与 query 同形状。
        """
        if identity is None:
            identity = query
        slots = self.deformable_attention(
            query=query,
            value=value,
            reference_points=reference_points,
            spatial_shapes=spatial_shapes,
            level_start_index=level_start_index,
            identity=identity,
        )
        return self.dropout(self.output_proj(slots)) + identity
