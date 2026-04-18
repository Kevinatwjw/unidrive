"""首帧多视角 RGB 编码器。

基于 DGGT Aggregator 架构，复用 VGGT 预训练的 DINOv2-ViT-L/14 骨干
+ 24 层 Frame/Global Alternating Attention（全部冻结）。

物理维度约定（在下面 `_forward_impl` 中反复出现）：
- B: batch size
- S: 视角数（nuScenes 为 6）
- C_in=3: 原图通道
- H, W: 原图 HxW（默认 448x784）
- H_patch=H/14, W_patch=W/14: patch grid（ViT-L/14）
- P=H_patch*W_patch: patch token 数
- P_total=patch_start_idx + P: 含特殊 token 后总数（camera + register + patch）
- C: DINOv2 隐藏维（VIT-L/14 → 1024）
布局切换语义：
- `(B*S, ..., C)` → per-frame 内注意力（frame attention）
- `(B, S*P_total, C)` → 跨视角全局注意力（global attention）
- `(B, S, H_patch, W_patch, C)` → 下游投影 / 采样

加载策略:
  方案 A (推荐): 提供 vggt_ckpt_path → 一次性加载 backbone + attention + tokens
  方案 B (降级): 仅提供 dino_pretrained_path → 只加载 backbone，attention 随机初始化

参考:
- DGGT (aggregator.py): 完整的 24 层 alternating attention
  https://github.com/facebookresearch/dggt
- VGGT (CVPR 2025): 验证 alternating attention 在多视角 3D 感知中的有效性
  https://huggingface.co/facebook/VGGT-1B
- DINOv2: 自监督视觉基础模型
  https://github.com/facebookresearch/dinov2
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn as nn

from .layers import PatchEmbed
from .layers.block import Block
from .layers.rope import RotaryPositionEmbedding2D, PositionGetter
from .layers.vision_transformer import vit_large

logger = logging.getLogger(__name__)

_RESNET_MEAN = [0.485, 0.456, 0.406]
_RESNET_STD = [0.229, 0.224, 0.225]


def _slice_expand_and_flatten(
    token_tensor: torch.Tensor, B: int, S: int
) -> torch.Tensor:
    """处理 camera/register token 的帧展开。

    token_tensor: [1, 2, X, C]
    → 第一帧用 index=0，其余帧用 index=1
    → 拼接后 flatten 为 [B*S, X, C]
    """
    query = token_tensor[:, 0:1, ...].expand(B, 1, *token_tensor.shape[2:])
    others = token_tensor[:, 1:, ...].expand(B, S - 1, *token_tensor.shape[2:])
    combined = torch.cat([query, others], dim=1)
    return combined.reshape(B * S, *combined.shape[2:])


class RGBEncoder(nn.Module):
    """首帧多视角 RGB 编码器。

    输入: [B, S, 3, H, W] (S=6 视角)
    输出:
        patch_tokens: [B, S, H_p, W_p, C]  编码后的图像特征
        image_feature: [B, S, H_p, W_p, C]  DINOv2 原始 patch tokens（冻结特征）
        intermediate_tokens: list[[B, S, H_p, W_p, C]] 中间层 patch token（可选）
    """

    # DINOv2-ViT-L/14 架构常量（不需要通过 config 修改）
    IMG_SIZE: int = 518
    PATCH_SIZE: int = 14
    EMBED_DIM: int = 1024
    DEPTH: int = 24
    NUM_HEADS: int = 16
    MLp_RATIO: float = 4.0
    NUM_REG_TOKENS: int = 4

    def __init__(
        self,
        pretrained_path: Optional[str] = None,
        freeze_backbone: bool = True,
        freeze_attention: bool = True,
    ):
        super().__init__()

        img_size = self.IMG_SIZE
        patch_size = self.PATCH_SIZE
        embed_dim = self.EMBED_DIM
        depth = self.DEPTH
        num_heads = self.NUM_HEADS
        mlp_ratio = self.MLp_RATIO
        num_register_tokens = self.NUM_REG_TOKENS
        qk_norm = True
        rope_freq = 100
        init_values = 0.01

        self.embed_dim = embed_dim
        self.depth = depth
        self.patch_size = patch_size
        self.freeze_backbone = freeze_backbone
        self.freeze_attention = freeze_attention

        self.patch_embed = vit_large(
            img_size=img_size,
            patch_size=patch_size,
            num_register_tokens=num_register_tokens,
            interpolate_antialias=True,
            interpolate_offset=0.0,
            block_chunks=0,
            init_values=1.0,
        )

        if freeze_backbone:
            for param in self.patch_embed.parameters():
                param.requires_grad_(False)
            if hasattr(self.patch_embed, "mask_token"):
                self.patch_embed.mask_token.requires_grad_(False)

        self.rope = RotaryPositionEmbedding2D(frequency=rope_freq) if rope_freq > 0 else None
        self.position_getter = PositionGetter() if self.rope is not None else None

        self.frame_blocks = nn.ModuleList([
            Block(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio,
                qkv_bias=True, proj_bias=True, ffn_bias=True,
                init_values=init_values, qk_norm=qk_norm, rope=self.rope,
            )
            for _ in range(depth)
        ])
        self.global_blocks = nn.ModuleList([
            Block(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio,
                qkv_bias=True, proj_bias=True, ffn_bias=True,
                init_values=init_values, qk_norm=qk_norm, rope=self.rope,
            )
            for _ in range(depth)
        ])

        self.camera_token = nn.Parameter(torch.randn(1, 2, 1, embed_dim))
        self.register_token = nn.Parameter(torch.randn(1, 2, num_register_tokens, embed_dim))
        self.patch_start_idx = 1 + num_register_tokens

        nn.init.normal_(self.camera_token, std=1e-6)
        nn.init.normal_(self.register_token, std=1e-6)

        self.intermediate_layer_idx: list[int] = [4, 11, 17, 23]
        self._intermediate_set: set[int] = set(self.intermediate_layer_idx)

        if freeze_attention:
            self._freeze_attention_blocks()

        for name, value in (
            ("_resnet_mean", _RESNET_MEAN),
            ("_resnet_std", _RESNET_STD),
        ):
            self.register_buffer(
                name,
                torch.FloatTensor(value).view(1, 1, 3, 1, 1),
                persistent=False,
            )

    # ------------------------------------------------------------------
    # Freeze helpers
    # ------------------------------------------------------------------

    def _freeze_attention_blocks(self) -> None:
        """冻结 frame_blocks, global_blocks, camera_token, register_token。"""
        for param in self.frame_blocks.parameters():
            param.requires_grad_(False)
        for param in self.global_blocks.parameters():
            param.requires_grad_(False)
        self.camera_token.requires_grad_(False)
        self.register_token.requires_grad_(False)

    @property
    def fully_frozen(self) -> bool:
        return self.freeze_backbone and self.freeze_attention

    # ------------------------------------------------------------------
    # Weight loading
    # ------------------------------------------------------------------

    def load_vggt_aggregator(
        self,
        vggt_path: str,
        *,
        strict: bool = False,
    ) -> None:
        """从 VGGT 完整 checkpoint 加载 Aggregator 权重（backbone + attention + tokens）。

        VGGT checkpoint 的 key 格式:
            aggregator.patch_embed.cls_token
            aggregator.frame_blocks.0.norm1.weight
            aggregator.global_blocks.0.norm1.weight
            aggregator.camera_token
            aggregator.register_token
            camera_head.xxx  (忽略)
            point_head.xxx   (忽略)
            ...

        本方法自动:
        1. 过滤出 aggregator.* 前缀的 key
        2. 剥离 'aggregator.' 前缀
        3. 加载到 RGBEncoder（结构与 Aggregator 一致）

        这会同时加载 DINOv2 backbone 权重，无需再单独调用
        load_pretrained_backbone()。

        Args:
            vggt_path: VGGT model.pt 路径（完整模型 ~4GB，或提取后的
                       aggregator-only 文件 ~2.4GB）。
            strict: 是否严格匹配。默认 False。
        """
        path = Path(vggt_path)
        if not path.is_file():
            raise FileNotFoundError(
                f"VGGT checkpoint not found: {path}\n"
                f"请下载: https://huggingface.co/facebook/VGGT-1B/resolve/main/model.pt"
            )

        logger.info("Loading VGGT aggregator weights from: %s", path)
        raw_state = torch.load(str(path), map_location="cpu", weights_only=True)

        if isinstance(raw_state, dict) and "model" in raw_state:
            raw_state = raw_state["model"]

        # 提取 aggregator.* 前缀的 key，剥离前缀
        prefix = "aggregator."
        agg_state: dict[str, torch.Tensor] = {}
        for k, v in raw_state.items():
            if k.startswith(prefix):
                agg_state[k[len(prefix):]] = v

        if not agg_state:
            # 可能是已提取的 aggregator-only checkpoint（无前缀）
            agg_state = raw_state
            logger.info("No 'aggregator.' prefix found; treating as aggregator-only checkpoint.")

        info = self.load_state_dict(agg_state, strict=strict)
        loaded = len(agg_state) - len(info.unexpected_keys)
        logger.info(
            "VGGT aggregator loaded: %d keys matched, %d missing, %d unexpected",
            loaded, len(info.missing_keys), len(info.unexpected_keys),
        )
        if info.missing_keys:
            logger.warning("Missing keys (first 15): %s", info.missing_keys[:15])
        if info.unexpected_keys:
            logger.info("Unexpected keys (first 15): %s", info.unexpected_keys[:15])

    def load_pretrained_backbone(
        self,
        pretrained_path: Optional[str] = None,
        *,
        strict: bool = False,
    ) -> None:
        """加载 DINOv2 官方预训练权重到 self.patch_embed (DinoVisionTransformer)。

        仅在不使用 VGGT 完整权重时需要调用。如果已调用
        load_vggt_aggregator()，则无需再调用本方法。
        """
        if pretrained_path is None:
            logger.warning("pretrained_path is None, skipping backbone weight loading.")
            return

        path = Path(pretrained_path)
        if not path.is_file():
            raise FileNotFoundError(
                f"DINOv2 pretrained weight not found: {path}\n"
                f"请下载: https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_reg4_pretrain.pth"
            )

        logger.info("Loading DINOv2 backbone weights from: %s", path)
        state_dict = torch.load(str(path), map_location="cpu", weights_only=True)

        if isinstance(state_dict, dict) and "model" in state_dict:
            state_dict = state_dict["model"]

        info = self.patch_embed.load_state_dict(state_dict, strict=strict)
        loaded = len(state_dict) - len(info.unexpected_keys)
        logger.info(
            "DINOv2 backbone loaded: %d keys matched, %d missing, %d unexpected",
            loaded, len(info.missing_keys), len(info.unexpected_keys),
        )
        if info.missing_keys:
            logger.warning("Missing keys (first 10): %s", info.missing_keys[:10])
        if info.unexpected_keys:
            logger.info("Unexpected keys (first 10): %s", info.unexpected_keys[:10])

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def _forward_impl(
        self,
        images: torch.Tensor,
        return_backbone_features: bool = False,
        return_intermediate: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[list[torch.Tensor]]]:
        B, S, C_in, H, W = images.shape

        images_norm = (images - self._resnet_mean) / self._resnet_std
        images_flat = images_norm.reshape(B * S, C_in, H, W)

        patch_out = self.patch_embed(images_flat)

        if isinstance(patch_out, dict):
            patch_tokens = patch_out["x_norm_patchtokens"]
        else:
            patch_tokens = patch_out

        _, P, C = patch_tokens.shape
        H_patch = H // self.patch_size
        W_patch = W // self.patch_size

        image_feature = None
        if return_backbone_features:
            image_feature = patch_tokens.reshape(B, S, H_patch, W_patch, C)

        camera_token = _slice_expand_and_flatten(self.camera_token, B, S)
        register_token = _slice_expand_and_flatten(self.register_token, B, S)

        tokens = torch.cat([camera_token, register_token, patch_tokens], dim=1)

        pos = None
        if self.rope is not None:
            pos = self.position_getter(B * S, H_patch, W_patch, device=images.device)
            pos = pos + 1
            pos_special = torch.zeros(
                B * S, self.patch_start_idx, 2, device=images.device, dtype=pos.dtype
            )
            pos = torch.cat([pos_special, pos], dim=1)

        _, P_total, C = tokens.shape

        intermediate_tokens: list[torch.Tensor] = []

        for i in range(self.depth):
            if tokens.shape != (B * S, P_total, C):
                tokens = tokens.reshape(B, S, P_total, C).reshape(B * S, P_total, C)
            if pos is not None and pos.shape != (B * S, P_total, 2):
                pos = pos.reshape(B, S, P_total, 2).reshape(B * S, P_total, 2)
            tokens = self.frame_blocks[i](tokens, pos=pos)

            if tokens.shape != (B, S * P_total, C):
                tokens = tokens.reshape(B, S, P_total, C).reshape(B, S * P_total, C)
            if pos is not None and pos.shape != (B, S * P_total, 2):
                pos = pos.reshape(B, S, P_total, 2).reshape(B, S * P_total, 2)
            tokens = self.global_blocks[i](tokens, pos=pos)

            if return_intermediate and i in self._intermediate_set:
                _t = tokens.reshape(B, S, P_total, C)
                _patch = _t[:, :, self.patch_start_idx:, :]
                intermediate_tokens.append(
                    _patch.reshape(B, S, H_patch, W_patch, C)
                )

        tokens = tokens.reshape(B, S, P_total, C)
        patch_tokens_out = tokens[:, :, self.patch_start_idx:, :]
        patch_tokens_out = patch_tokens_out.reshape(B, S, H_patch, W_patch, C)

        return (
            patch_tokens_out,
            image_feature,
            intermediate_tokens if return_intermediate else None,
        )

    def forward(
        self,
        images: torch.Tensor,
        return_backbone_features: bool = False,
        return_intermediate: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[list[torch.Tensor]]]:
        """
        Args:
            images: [B, S, 3, H, W] RGB 图像，值域 [0, 1]
            return_backbone_features: 是否返回 DINOv2 backbone 原始 patch tokens。
            return_intermediate: 是否返回中间层 patch tokens（用于 DPT 融合）。

        Returns:
            patch_tokens: [B, S, H_p, W_p, C] 经 alternating attention 后的特征
            image_feature: [B, S, H_p, W_p, C] DINOv2 冻结 patch tokens（可选）
            intermediate_tokens: list[[B, S, H_p, W_p, C]] 中间层 patch tokens（可选）
        """
        if self.fully_frozen:
            with torch.no_grad():
                return self._forward_impl(
                    images, return_backbone_features, return_intermediate,
                )
        return self._forward_impl(
            images, return_backbone_features, return_intermediate,
        )
