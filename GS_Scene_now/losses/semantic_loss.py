"""语义一致性损失模块。

[Semantic Loss] 动静分流策略：
- 静态分支：子类归并后的 CrossEntropy（17/18/19 -> 11）
- 动态分支：Focal Loss（由外部 dynamic_mask 标识）
- 3D 辅助分支：体素级 CrossEntropy（补全遮挡）

数据流约定：
    dataset 负责解码原始 mask（101-116 → 1-16，255 → 0），
    输出已清洗的 gt_labels [0-16] 和独立的 dynamic_mask [bool]。
    loss 不再接触原始编码，只依赖这两个字段做动静分流。

参考实现：
- GaussianOcc/utils/losses/focal_loss.py
- SUGOcc/sugocc/utils/lovasz_softmax.py
- SUGOcc/maskdino/models/criterion.py
"""

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .functional import focal_loss, lovasz_softmax


class SemanticConsistencyLoss(nn.Module):
    """语义一致性损失（动静分流）。

    GT 语义标签已由 dataset 解码为 [0, 16]，动态/静态分类
    由外部传入的 ``dynamic_mask`` 决定，不依赖魔法数字。

    分支策略：
        - **静态分支**: 非动态、非 ignore 的像素 → 边界加权 CE + 可选 Lovasz
        - **动态分支**: ``dynamic_mask == True`` 的像素 → Focal Loss
        - **3D 辅助分支**: 体素级 CE（可选）
    """

    SUBCLASS_TO_COLLAPSE = [17, 18, 19]
    COLLAPSE_TARGET = 11

    def __init__(
        self,
        num_classes: int = 20,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
        lambda_dynamic: float = 2.0,
        lambda_aux: float = 0.5,
        ignore_index: int = 0,
        use_lovasz: bool = False,
        boundary_weight: float = 5.0,
        boundary_kernel: int = 7,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
        self.lambda_dynamic = lambda_dynamic
        self.lambda_aux = lambda_aux
        self.ignore_index = ignore_index
        self.use_lovasz = use_lovasz
        self.boundary_weight = boundary_weight
        self.boundary_kernel = boundary_kernel

    def _collapse_subclasses(self, pred_logits: Tensor) -> Tensor:
        """子类归并：将 17/18/19 的 logits 累加到 11。"""
        collapsed = pred_logits.clone()
        C = pred_logits.shape[1]

        if C <= max(self.SUBCLASS_TO_COLLAPSE):
            return collapsed

        for subclass_id in self.SUBCLASS_TO_COLLAPSE:
            if subclass_id < C:
                collapsed[:, self.COLLAPSE_TARGET] += collapsed[:, subclass_id]
                collapsed[:, subclass_id] = float("-inf")

        return collapsed

    @staticmethod
    def _squeeze_query_tensor(query_tensor: Optional[Tensor]) -> Optional[Tensor]:
        if query_tensor is None:
            return None
        if query_tensor.dim() == 3 and query_tensor.shape[-1] == 1:
            return query_tensor.squeeze(-1)
        return query_tensor

    def _build_active_query_weights(
        self,
        *,
        num_voxels: int,
        num_queries: int,
        device: torch.device,
        dtype: torch.dtype,
        query_keep: Optional[Tensor],
        query_occ: Optional[Tensor],
        query_priority: Optional[Tensor],
        fallback_policy: str,
    ) -> Tuple[Tensor, Dict[str, Tensor]]:
        """为 active-only auxiliary 构建每体素 query 权重。"""
        if fallback_policy != "query_occ_then_uniform":
            raise ValueError(f"Unsupported fallback_policy: {fallback_policy}")

        weights = torch.full(
            (num_voxels, num_queries),
            fill_value=1.0 / max(num_queries, 1),
            device=device,
            dtype=dtype,
        )
        active_query_ratio = torch.tensor(0.0, device=device, dtype=dtype)
        fallback_occ_ratio = torch.tensor(0.0, device=device, dtype=dtype)
        fallback_soft_ratio = torch.tensor(0.0, device=device, dtype=dtype)
        fallback_uniform_ratio = torch.tensor(0.0, device=device, dtype=dtype)

        keep = self._squeeze_query_tensor(query_keep)
        occ = self._squeeze_query_tensor(query_occ)
        priority = self._squeeze_query_tensor(query_priority)
        occ_detached = None
        if occ is not None:
            occ_detached = occ.detach().to(device=device, dtype=dtype)
        priority_detached = None
        if priority is not None:
            priority_detached = priority.detach().to(device=device, dtype=dtype)

        if keep is not None:
            keep_detached = keep.detach().to(device=device, dtype=dtype)
            keep_binary = (keep_detached > 0.5).to(dtype=dtype)
            active_query_ratio = keep_binary.mean()
            active_voxels = keep_binary.sum(dim=1) > 0
            if active_voxels.any():
                active_weights = keep_binary[active_voxels]
                active_weights = (
                    active_weights / active_weights.sum(dim=1, keepdim=True).clamp(min=1.0)
                ).to(dtype=dtype)
                weights[active_voxels] = active_weights
            fallback_mask = ~active_voxels
        else:
            fallback_mask = torch.ones(num_voxels, device=device, dtype=torch.bool)

        if fallback_mask.any() and occ_detached is not None:
            occ_weights = occ_detached[fallback_mask].clamp(min=0.0)
            occ_den = occ_weights.sum(dim=1, keepdim=True)
            occ_valid = occ_den.squeeze(1) > 1e-6
            if occ_valid.any():
                normalized = (
                    occ_weights[occ_valid] / occ_den[occ_valid].clamp(min=1e-6)
                ).to(dtype=dtype)
                fallback_indices = fallback_mask.nonzero(as_tuple=False).squeeze(1)
                selected_indices = fallback_indices[occ_valid]
                weights[selected_indices] = normalized
                fallback_occ_ratio = weights.new_tensor(selected_indices.numel() / max(num_voxels, 1))
                fallback_mask = fallback_mask.clone()
                fallback_mask[selected_indices] = False

        if fallback_mask.any() and priority_detached is not None:
            priority_weights = priority_detached[fallback_mask].clamp(min=0.0)
            priority_den = priority_weights.sum(dim=1, keepdim=True)
            priority_valid = priority_den.squeeze(1) > 1e-6
            if priority_valid.any():
                normalized = (
                    priority_weights[priority_valid] / priority_den[priority_valid].clamp(min=1e-6)
                ).to(dtype=dtype)
                fallback_indices = fallback_mask.nonzero(as_tuple=False).squeeze(1)
                selected_indices = fallback_indices[priority_valid]
                weights[selected_indices] = normalized
                fallback_soft_ratio = weights.new_tensor(selected_indices.numel() / max(num_voxels, 1))
                fallback_mask = fallback_mask.clone()
                fallback_mask[selected_indices] = False

        if fallback_mask.any():
            uniform = torch.full(
                (int(fallback_mask.sum().item()), num_queries),
                fill_value=1.0 / max(num_queries, 1),
                device=device,
                dtype=dtype,
            )
            weights[fallback_mask] = uniform
            fallback_uniform_ratio = fallback_mask.float().mean()

        return weights, {
            "aux_3d_active_query_ratio": active_query_ratio,
            "aux_3d_fallback_occ_ratio": fallback_occ_ratio,
            "aux_3d_fallback_soft_ratio": fallback_soft_ratio,
            "aux_3d_fallback_uniform_ratio": fallback_uniform_ratio,
        }

    def compute_3d_aux(
        self,
        voxel_feat: Tensor,
        voxel_label: Tensor,
        *,
        query_keep: Optional[Tensor] = None,
        query_occ: Optional[Tensor] = None,
        query_priority: Optional[Tensor] = None,
        query_scope: str = "active_only",
        fallback_policy: str = "query_occ_then_uniform",
    ) -> tuple[Tensor, Dict[str, Tensor]]:
        """计算纯 3D 体素辅助损失（query 级 CE 弱辅助）。

        支持两种输入形状：
            - [N, C]：每体素一个语义 logit
            - [N, K, C]：每体素 K 个高斯语义 logit
        """
        zero = voxel_feat.new_tensor(0.0)
        if voxel_feat.dim() == 3:
            n_vox, k, c = voxel_feat.shape
            if voxel_label.shape[0] != n_vox:
                raise ValueError(
                    f"voxel_feat [N,K,C] 的 N={n_vox} 与 voxel_label 的 "
                    f"N={voxel_label.shape[0]} 不一致"
                )
            feat_flat = voxel_feat.reshape(n_vox * k, c)
            label_flat = voxel_label.repeat_interleave(k)
            ce_flat = F.cross_entropy(
                feat_flat,
                label_flat.long(),
                ignore_index=self.ignore_index,
                reduction="none",
            ).reshape(n_vox, k)
            valid_voxel = voxel_label != self.ignore_index

            if query_scope == "all":
                query_weight = torch.full(
                    (n_vox, k),
                    fill_value=1.0 / max(k, 1),
                    device=voxel_feat.device,
                    dtype=voxel_feat.dtype,
                )
                aux_stats = {
                    "aux_3d_active_query_ratio": voxel_feat.new_tensor(1.0),
                    "aux_3d_fallback_occ_ratio": zero,
                    "aux_3d_fallback_uniform_ratio": zero,
                }
            elif query_scope == "active_only":
                query_weight, aux_stats = self._build_active_query_weights(
                    num_voxels=n_vox,
                    num_queries=k,
                    device=voxel_feat.device,
                    dtype=voxel_feat.dtype,
                    query_keep=query_keep,
                    query_occ=query_occ,
                    query_priority=query_priority,
                    fallback_policy=fallback_policy,
                )
            elif query_scope == "struct_soft":
                query_weight, aux_stats = self._build_active_query_weights(
                    num_voxels=n_vox,
                    num_queries=k,
                    device=voxel_feat.device,
                    dtype=voxel_feat.dtype,
                    query_keep=None,
                    query_occ=query_occ,
                    query_priority=query_priority,
                    fallback_policy=fallback_policy,
                )
            else:
                raise ValueError(f"Unsupported query_scope: {query_scope}")

            voxel_loss = (ce_flat * query_weight).sum(dim=1)
            if valid_voxel.any():
                loss_aux_ce = voxel_loss[valid_voxel].mean()
            else:
                loss_aux_ce = zero
        elif voxel_feat.dim() == 2:
            if voxel_feat.shape[0] != voxel_label.shape[0]:
                raise ValueError(
                    f"voxel_feat [N,C] 的 N={voxel_feat.shape[0]} 与 "
                    f"voxel_label 的 N={voxel_label.shape[0]} 不一致"
                )
            valid_voxel = voxel_label != self.ignore_index
            if valid_voxel.any():
                loss_aux_ce = F.cross_entropy(
                    voxel_feat[valid_voxel],
                    voxel_label[valid_voxel].long(),
                    ignore_index=self.ignore_index,
                )
            else:
                loss_aux_ce = zero
            aux_stats = {
                "aux_3d_active_query_ratio": voxel_feat.new_tensor(1.0),
                "aux_3d_fallback_occ_ratio": zero,
                "aux_3d_fallback_uniform_ratio": zero,
            }
        else:
            raise ValueError(f"Unsupported voxel_feat shape: {tuple(voxel_feat.shape)}")

        aux_logs = {
            "loss_aux_ce": loss_aux_ce.detach(),
            **{k: v.detach() for k, v in aux_stats.items()},
        }
        return loss_aux_ce, aux_logs

    def forward(
        self,
        pred_logits: Tensor,
        gt_labels: Tensor,
        dynamic_mask: Optional[Tensor] = None,
        voxel_feat: Optional[Tensor] = None,
        voxel_label: Optional[Tensor] = None,
        query_keep: Optional[Tensor] = None,
        query_occ: Optional[Tensor] = None,
        query_priority: Optional[Tensor] = None,
        query_scope: str = "active_only",
        fallback_policy: str = "query_occ_then_uniform",
    ) -> Dict[str, Tensor]:
        """计算语义一致性损失。

        Args:
            pred_logits: 预测语义 logits [B, C, H, W]。
            gt_labels: 已解码的语义标签 [B, H, W]，值域 [0, 16]。
                0 = ignore，1-16 = 语义类别（动态物体已还原为原始 ID）。
            dynamic_mask: 动态物体逐像素标记 [B, H, W]，float 0/1 或 bool。
                为 ``None`` 时所有像素走静态分支。
            voxel_feat: 可选的 3D 体素特征 [N_voxels, C]。
            voxel_label: 可选的 3D 体素标签 [N_voxels]。

        Returns:
            包含 loss_static, loss_dynamic, loss_aux, loss_semantic 的字典。
        """
        B, C, H, W = pred_logits.shape

        # ---- 有效像素（非 ignore） ----
        valid = gt_labels != self.ignore_index

        # ---- 动静分流 ----
        if dynamic_mask is not None:
            dyn_bool = dynamic_mask.bool()
        else:
            dyn_bool = torch.zeros_like(valid)

        static_px = valid & ~dyn_bool
        dynamic_px = valid & dyn_bool

        # ---- 子类归并后的 GT (17/18/19 → 11) ----
        gt_collapsed = gt_labels.clone()
        for sub_id in self.SUBCLASS_TO_COLLAPSE:
            gt_collapsed[gt_collapsed == sub_id] = self.COLLAPSE_TARGET

        losses: Dict[str, Tensor] = {}
        loss_lovasz_static = pred_logits.new_tensor(0.0)

        # ========== 1. 静态分支（边界自适应 Split Aggregation） ==========
        # 参考: Conditional Boundary Loss (IEEE 2023), FADC (2024)
        collapsed_logits = self._collapse_subclasses(pred_logits)

        if static_px.any():
            logits_bhwc = collapsed_logits.permute(0, 2, 3, 1)

            # 逐像素 CE（不聚合）
            ce_loss_all = F.cross_entropy(
                logits_bhwc[static_px],
                gt_collapsed[static_px].long().clamp(0, C - 1),
                reduction="none",
            )

            # 形态学膨胀提取语义边界，隔离 ignore 区域避免虚假边缘
            ksize = self.boundary_kernel
            pad = ksize // 2
            gt_for_edge = gt_collapsed.clone().float()
            gt_for_edge[gt_collapsed == self.ignore_index] = -1.0
            gt_2d = gt_for_edge.unsqueeze(1)                              # [B,1,H,W]
            gt_max = F.max_pool2d(gt_2d, kernel_size=ksize, stride=1, padding=pad)
            gt_min = -F.max_pool2d(-gt_2d, kernel_size=ksize, stride=1, padding=pad)
            edge_mask_2d = ((gt_max != gt_min).squeeze(1)                 # [B,H,W]
                           & (gt_collapsed != self.ignore_index))

            # Split Aggregation: 边界 / 主体分别聚合再加权合并
            edge_mask_1d = edge_mask_2d[static_px]
            n_edge = edge_mask_1d.sum()
            n_body = (~edge_mask_1d).sum()

            loss_edge = ce_loss_all[edge_mask_1d].mean() if n_edge > 0 else ce_loss_all.new_tensor(0.0)
            loss_body = ce_loss_all[~edge_mask_1d].mean() if n_body > 0 else ce_loss_all.new_tensor(0.0)

            loss_static = loss_body + self.boundary_weight * loss_edge

            if self.use_lovasz:
                static_labels = gt_collapsed.clone()
                static_labels[~static_px] = self.ignore_index
                probs_static = F.softmax(collapsed_logits, dim=1)
                loss_lovasz_static = lovasz_softmax(
                    probs_static,
                    static_labels,
                    classes="present",
                    ignore=self.ignore_index,
                )
                loss_static = loss_static + loss_lovasz_static
        else:
            loss_static = pred_logits.new_tensor(0.0)

        losses["loss_static"] = loss_static
        if self.use_lovasz:
            losses["loss_lovasz_static"] = loss_lovasz_static

        # ========== 2. 动态分支（Focal Loss） ==========
        if dynamic_px.any():
            logits_bhwc = pred_logits.permute(0, 2, 3, 1)
            loss_dynamic = focal_loss(
                logits_bhwc[dynamic_px],
                gt_labels[dynamic_px].long().clamp(0, C - 1),
                alpha=self.focal_alpha,
                gamma=self.focal_gamma,
                ignore_index=self.ignore_index,
                reduction="mean",
            )
        else:
            loss_dynamic = pred_logits.new_tensor(0.0)

        losses["loss_dynamic"] = loss_dynamic

        # ========== 3. 3D 辅助分支（query 级 CE 弱辅助） ==========
        if voxel_feat is not None and voxel_label is not None:
            loss_aux, aux_log = self.compute_3d_aux(
                voxel_feat,
                voxel_label,
                query_keep=query_keep,
                query_occ=query_occ,
                query_priority=query_priority,
                query_scope=query_scope,
                fallback_policy=fallback_policy,
            )
            for key, value in aux_log.items():
                losses[key] = value
        else:
            loss_aux = pred_logits.new_tensor(0.0)

        losses["loss_aux"] = loss_aux

        # ========== 4. 总损失 ==========
        losses["loss_semantic"] = (
            loss_static
            + self.lambda_dynamic * loss_dynamic
            + self.lambda_aux * loss_aux
        )

        return losses


class SemanticCELoss(nn.Module):
    """简化版语义损失（仅 CrossEntropy）。"""

    def __init__(
        self,
        num_classes: int = 20,
        ignore_index: int = 0,
        class_weights: Optional[Tensor] = None,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        if class_weights is not None:
            self.register_buffer("class_weights", class_weights)
        else:
            self.class_weights = None

    def forward(self, pred_logits: Tensor, gt_labels: Tensor) -> Tensor:
        return F.cross_entropy(
            pred_logits,
            gt_labels.long(),
            weight=self.class_weights,
            ignore_index=self.ignore_index,
        )
