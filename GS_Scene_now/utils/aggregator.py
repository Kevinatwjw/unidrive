"""场景聚合器 — 流式推理 + 多帧联合训练的核心管理器。

提供两种时间衰减策略:
1. temporal_opacity_decay (学习型): DGGT alpha_t，需要网络输出 gamma。
   多帧联合训练时 gamma 通过 alpha_t → opacity → rasterization 获得
   渲染 loss 梯度（参考 DGGT train.py line 161-163）。
2. recency_opacity_decay (启发式): 纯指数衰减，不需要网络输出。
   单帧训练或推理时使用，作为 alpha_t 的 fallback。

核心架构:
- Novelty Masking (GlobalOccMap): OCC 层面硬去重
- 动静分离: 语义 ID 硬分离（静态全局池 + 动态逐帧）
- 坐标变换: ego→global→ego（参考 StreetGaussians）
"""

from __future__ import annotations

import logging
import math
from typing import Dict, Optional

import torch
import torch.nn as nn
from torch import Tensor

from .global_occ_map import GlobalOccMap

logger = logging.getLogger(__name__)

STATIC_SEMANTIC_IDS: list[int] = [11, 12, 13, 14, 15, 16]


# ---------------------------------------------------------------------------
# 学习型时间衰减 — 多帧联合训练时使用
# ---------------------------------------------------------------------------

def temporal_opacity_decay(
    t_render: Tensor,
    t_source: Tensor,
    opacity: Tensor,
    gamma: Tensor,
    gamma_floor: float = 0.1,
) -> Tensor:
    """DGGT-style alpha_t: 可微分时间衰减（训练中参与梯度路径）。

    公式 (与 DGGT train.py line 161-163 一致):
        sigma = ln(gamma_floor) / (gamma^2 + eps)
        conf  = exp(sigma * (t_source - t_render)^2)
        opacity' = opacity * conf

    梯度路径 (多帧训练):
        rendering_loss → opacity' → conf → sigma → gamma → conf head
        这让 conf 头通过渲染 loss 获得有意义的梯度信号。

    Args:
        t_render: 当前渲染目标帧的时间戳，标量或 [1]。
        t_source: 每个高斯的源帧时间戳 [N] 或 [N, 1]。
        opacity: 基础不透明度 [N, 1]。
        gamma: 网络预测的 lifespan confidence [N, 1]。
        gamma_floor: 衰减下限 (DGGT 使用 0.1)。

    Returns:
        时间衰减后的不透明度 [N, 1]，保持梯度计算图。
    """
    conf = temporal_confidence_gate(
        t_render=t_render,
        t_source=t_source,
        gamma=gamma,
        gamma_floor=gamma_floor,
    )
    return opacity * conf


def temporal_confidence_gate(
    t_render: Tensor,
    t_source: Tensor,
    gamma: Tensor,
    gamma_floor: float = 0.1,
) -> Tensor:
    """Return DGGT-style temporal confidence gate without mutating alpha heads."""
    if t_source.dim() == 1:
        t_source = t_source.unsqueeze(-1)
    sigma = math.log(gamma_floor) / (gamma ** 2 + 1e-6)
    return torch.exp(sigma * (t_source - t_render) ** 2)


def compute_lifespan_loss(gamma: Tensor) -> Tensor:
    """Lifespan 正则化: 鼓励长寿命 (静态假设偏置)。

    公式 (与 DGGT train.py line 201 一致):
        L = mean(|1 / gamma|)

    物理含义: gamma 越大 → 衰减越慢 → 越"长寿"。
    正则项惩罚 1/gamma 的绝对值，即惩罚过快衰减。
    这对应"大多数场景是静态的"这一先验假设。

    注意: 这个 loss 本身不足以训练 gamma（单帧训练时）。
    多帧训练中，alpha_t 通过渲染 loss 提供主要梯度，
    此正则项仅作为辅助约束防止 gamma 发散。

    Args:
        gamma: lifespan confidence [N, 1] 或 [N]。

    Returns:
        标量 loss。
    """
    return torch.abs(1.0 / (gamma + 1e-6)).mean()


# ---------------------------------------------------------------------------
# 启发式时间衰减 — 单帧训练 / 推理 fallback
# ---------------------------------------------------------------------------

def recency_opacity_decay(
    t_current: float,
    t_birth: Tensor,
    opacity: Tensor,
    half_life: float = 20.0,
    min_opacity: float = 0.01,
) -> Tensor:
    """基于时间新鲜度的指数衰减（不需要学习型参数）。

    数学公式:
        decay = exp(-ln(2) / half_life * |t_current - t_birth|)
        opacity' = opacity * decay

    物理含义: 经过 half_life 秒后，opacity 衰减为原来的 50%。
    这是一个纯粹的几何先验，不依赖网络输出。

    与 DGGT alpha_t 的区别:
    - DGGT: sigma = ln(0.1) / gamma0^2, 需要网络预测 gamma0 (confidence)
    - 本方案: sigma = -ln(2) / half_life, 纯超参数，无需网络预测

    Args:
        t_current: 当前帧时间戳。
        t_birth: 每个高斯的出生时间 [N, 1]。
        opacity: 原始不透明度 [N, 1]。
        half_life: 半衰期（秒）。对 2Hz 采样约 40 帧。
        min_opacity: 衰减下限。

    Returns:
        衰减后的不透明度 [N, 1]。
    """
    if t_birth.dim() == 1:
        t_birth = t_birth.unsqueeze(-1)

    dt = abs(t_current - t_birth)
    decay = torch.exp(-math.log(2.0) / half_life * dt)
    decayed = opacity * decay
    return torch.clamp(decayed, min=min_opacity)


def is_static_semantic(sem_ids: Tensor, static_ids: Tensor) -> Tensor:
    """判断语义 ID 是否属于静态类别。

    Args:
        sem_ids: 语义标签 [N]。
        static_ids: 静态类别 ID tensor。

    Returns:
        bool mask [N]，True = 静态。
    """
    return torch.isin(sem_ids, static_ids)


class GlobalSceneManager(nn.Module):
    """全局场景管理器 — 流式推理核心。

    职责:
    1. 维护 GlobalOccMap: 追踪已见全局体素坐标
    2. 计算 decode_mask: novel_static + all_dynamic → 送入 GeoRefiner
    3. 管理 Global Static GS Pool: 累积已生成的静态高斯
    4. 时间新鲜度衰减: 几何启发式（无需网络输出）
    5. 合并 static + dynamic: 组装每帧完整场景用于渲染

    使用流程 (每帧):
        1. manager.compute_decode_mask(coords, sem_ids, ego2global)
           → decode_mask [N], novel_static_mask [N]
        2. model(sem_ids, coords, bev_map, batch_idxs, decode_mask=mask)
           → raw_outputs [N_decode, K, ...]
        3. gaussian_adapter(raw_outputs, decode_coords)
           → gs_dict [N_decode*K, ...]
        4. manager.update(gs_dict, sem_ids_decode, timestamp, ego2global)
           → merged_gs for rendering
    """

    def __init__(
        self,
        static_ids: Optional[list[int]] = None,
        voxel_size: float = 0.4,
        occ_origin: tuple[float, float, float] = (-40.0, -40.0, -1.0),
        half_life: float = 20.0,
        prune_threshold: float = 0.01,
    ) -> None:
        """初始化全局场景管理器。

        Args:
            static_ids: 静态语义 ID 列表。
            voxel_size: 体素物理尺寸（米）。
            occ_origin: OCC 网格原点。
            half_life: 时间衰减半衰期（秒）。
            prune_threshold: 不透明度剪枝阈值。
        """
        super().__init__()

        if static_ids is None:
            static_ids = STATIC_SEMANTIC_IDS
        self.register_buffer(
            "static_ids_tensor",
            torch.tensor(static_ids, dtype=torch.long),
        )

        self.voxel_size = voxel_size
        self.half_life = half_life
        self.prune_threshold = prune_threshold

        self.global_occ_map = GlobalOccMap(
            voxel_size=voxel_size, occ_origin=occ_origin,
        )

        self.global_static_gs: Dict[str, Optional[Tensor]] = {}
        self._current_timestamp: float = 0.0

    # ------------------------------------------------------------------
    # Phase 1: Novelty Masking (before model forward)
    # ------------------------------------------------------------------

    def compute_decode_mask(
        self,
        coords: Tensor,
        sem_ids: Tensor,
        ego2global: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """计算推理时的 decode_mask。

        规则:
        - 动态体素: 始终解码（每帧形状/位置可变）
        - 静态体素: 仅 Novel（首次出现）的解码

        所有体素仍进入 SparseEncoder 保持卷积上下文。

        Args:
            coords: 体素索引 [N, 3]。
            sem_ids: 语义标签 [N]。
            ego2global: ego→global 变换矩阵 [4, 4]。

        Returns:
            decode_mask: [N] bool，需要解码的体素。
            novel_static_mask: [N] bool，仅 Novel 的静态体素。
        """
        static_mask = is_static_semantic(sem_ids, self.static_ids_tensor)
        dynamic_mask = ~static_mask

        novel_mask = torch.zeros(
            coords.shape[0], dtype=torch.bool, device=coords.device,
        )

        static_indices = torch.nonzero(static_mask, as_tuple=True)[0]
        if static_indices.numel() > 0:
            static_coords = coords[static_indices]
            novel_flags = self.global_occ_map.query_novelty_torch(
                static_coords, ego2global,
            )
            novel_mask[static_indices] = novel_flags

        novel_static_mask = static_mask & novel_mask
        decode_mask = dynamic_mask | novel_static_mask

        logger.debug(
            "decode_mask: %d/%d (dynamic=%d, novel_static=%d, seen_static=%d)",
            decode_mask.sum().item(),
            coords.shape[0],
            dynamic_mask.sum().item(),
            novel_static_mask.sum().item(),
            (static_mask & ~novel_mask).sum().item(),
        )

        return decode_mask, novel_static_mask

    # ------------------------------------------------------------------
    # Phase 2: Update global state (after model forward + adapter)
    # ------------------------------------------------------------------

    def update(
        self,
        new_gs: Dict[str, Tensor],
        sem_ids_decode: Tensor,
        timestamp: float,
        ego2global: Tensor,
        coords_decode: Optional[Tensor] = None,
        novel_static_mask_decode: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        """更新全局状态并返回当前帧的合并高斯。

        Args:
            new_gs: GaussianAdapter 输出（已展平）[M, ...]。
                键: xyz, rot, scale, opacity, sem。
            sem_ids_decode: 被解码体素的语义标签 [N_decode]。
            timestamp: 当前帧时间戳。
            ego2global: ego→global [4, 4]。
            coords_decode: 被解码体素的 ego 坐标 [N_decode, 3]。
            novel_static_mask_decode: [N_decode] bool。

        Returns:
            merged_gs: 合并后的高斯字典。
        """
        self._current_timestamp = timestamp
        device = new_gs["xyz"].device

        static_mask_decode = is_static_semantic(
            sem_ids_decode, self.static_ids_tensor,
        )
        dynamic_mask_decode = ~static_mask_decode

        K_per_voxel = (
            new_gs["xyz"].shape[0] // sem_ids_decode.shape[0]
            if sem_ids_decode.shape[0] > 0
            else 1
        )

        # --- 静态高斯: ego→global，追加到全局池 ---
        with torch.no_grad():
            if novel_static_mask_decode is not None:
                static_gs_mask = novel_static_mask_decode.unsqueeze(1).expand(
                    -1, K_per_voxel,
                ).reshape(-1)
            else:
                static_gs_mask = static_mask_decode.unsqueeze(1).expand(
                    -1, K_per_voxel,
                ).reshape(-1)

            static_gs = {k: v[static_gs_mask] for k, v in new_gs.items()}

            if static_gs["xyz"].shape[0] > 0:
                static_gs_global = self._ego_to_global_gs(static_gs, ego2global)
                self._append_static(static_gs_global, timestamp)

            if coords_decode is not None and novel_static_mask_decode is not None:
                self.global_occ_map.mark_seen_torch(
                    coords_decode, ego2global, novel_static_mask_decode,
                )

        # --- 动态高斯: 保留在 ego 坐标系 ---
        dynamic_gs_mask = dynamic_mask_decode.unsqueeze(1).expand(
            -1, K_per_voxel,
        ).reshape(-1)
        dynamic_gs = {k: v[dynamic_gs_mask] for k, v in new_gs.items()}

        # --- 合并: global_static (decayed) + dynamic_ego ---
        merged = self._merge_for_rendering(dynamic_gs, ego2global, device)

        return merged

    # ------------------------------------------------------------------
    # Phase 3: Rendering helpers
    # ------------------------------------------------------------------

    def _ego_to_global_gs(
        self,
        gs: Dict[str, Tensor],
        ego2global: Tensor,
    ) -> Dict[str, Tensor]:
        """将 ego 坐标系的高斯转换到 global 坐标系。

        参考: StreetGaussians parse_camera:
            obj_rot_world = ego_pose_rot ⊗ obj_rot
            obj_trans_world = ego_R @ obj_trans + ego_t
        """
        from .geometry import points_ego_to_world, quat_ego_to_world

        gs_global = {k: v.clone() for k, v in gs.items()}
        gs_global["xyz"] = points_ego_to_world(gs["xyz"], ego2global)
        gs_global["rot"] = quat_ego_to_world(gs["rot"], ego2global)
        return gs_global

    def _global_to_ego_gs(
        self,
        gs: Dict[str, Tensor],
        ego2global: Tensor,
    ) -> Dict[str, Tensor]:
        """将 global 坐标系的高斯转换到 ego 坐标系。"""
        from .geometry import invert_transform, points_world_to_ego, quat_world_to_ego

        world2ego = invert_transform(ego2global)
        gs_ego = {k: v.clone() for k, v in gs.items()}
        gs_ego["xyz"] = points_world_to_ego(gs["xyz"], world2ego)
        gs_ego["rot"] = quat_world_to_ego(gs["rot"], world2ego)
        return gs_ego

    def _append_static(
        self,
        new_static_global: Dict[str, Tensor],
        timestamp: float,
    ) -> None:
        """将新的静态高斯追加到全局池。"""
        device = new_static_global["xyz"].device
        num_new = new_static_global["xyz"].shape[0]

        t_birth = torch.full(
            (num_new, 1), timestamp, device=device, dtype=torch.float32,
        )

        if not self.global_static_gs or self.global_static_gs.get("xyz") is None:
            self.global_static_gs = {
                **{k: v.detach() for k, v in new_static_global.items()},
                "t_birth": t_birth,
            }
        else:
            for key in new_static_global:
                if key in self.global_static_gs:
                    self.global_static_gs[key] = torch.cat(
                        [self.global_static_gs[key],
                         new_static_global[key].detach()],
                        dim=0,
                    )
            self.global_static_gs["t_birth"] = torch.cat(
                [self.global_static_gs["t_birth"], t_birth], dim=0,
            )

        logger.debug(
            "Static GS pool: +%d → total %d",
            num_new, self.global_static_gs["xyz"].shape[0],
        )

    def _apply_temporal_decay_and_prune(self) -> None:
        """对全局静态池施加时间衰减并剪枝。

        策略选择:
        - 有 gamma (多帧训练模型): 使用学习型 temporal_opacity_decay
        - 无 gamma (单帧训练模型): fallback 到启发式 recency_opacity_decay
        """
        if not self.global_static_gs or self.global_static_gs.get("xyz") is None:
            return

        gs = self.global_static_gs
        if gs["xyz"].shape[0] == 0:
            return

        has_gamma = "gamma" in gs and gs["gamma"] is not None
        if has_gamma:
            decayed_opacity = temporal_opacity_decay(
                t_render=torch.tensor(
                    self._current_timestamp,
                    device=gs["opacity"].device,
                ),
                t_source=gs["t_birth"],
                opacity=gs["opacity"],
                gamma=gs["gamma"],
            )
        else:
            decayed_opacity = recency_opacity_decay(
                t_current=self._current_timestamp,
                t_birth=gs["t_birth"],
                opacity=gs["opacity"],
                half_life=self.half_life,
            )

        alive = (decayed_opacity > self.prune_threshold).squeeze(-1)

        if not alive.any():
            self.global_static_gs = {}
            return

        if not alive.all():
            for key in list(gs.keys()):
                if gs[key] is not None:
                    gs[key] = gs[key][alive]
            gs["opacity"] = decayed_opacity[alive]
        else:
            gs["opacity"] = decayed_opacity

    def _merge_for_rendering(
        self,
        dynamic_gs_ego: Dict[str, Tensor],
        ego2global: Tensor,
        device: torch.device,
    ) -> Dict[str, Tensor]:
        """合并静态地图（global→ego）和动态缓冲区用于渲染。

        参考: DGGT inference.py line 242-245 的 concat_list 策略
        """
        self._apply_temporal_decay_and_prune()

        render_keys = ["xyz", "rot", "scale", "opacity", "sem"]
        parts: list[Dict[str, Tensor]] = []

        has_static = (
            self.global_static_gs
            and self.global_static_gs.get("xyz") is not None
            and self.global_static_gs["xyz"].shape[0] > 0
        )
        if has_static:
            static_ego = self._global_to_ego_gs(
                self.global_static_gs, ego2global,
            )
            parts.append(
                {k: static_ego[k] for k in render_keys if k in static_ego},
            )

        has_dynamic = (
            dynamic_gs_ego.get("xyz") is not None
            and dynamic_gs_ego["xyz"].shape[0] > 0
        )
        if has_dynamic:
            valid = (
                dynamic_gs_ego["opacity"] > self.prune_threshold
            ).squeeze(-1)
            if valid.any():
                parts.append(
                    {k: dynamic_gs_ego[k][valid]
                     for k in render_keys if k in dynamic_gs_ego},
                )

        if not parts:
            sem_dim = 20
            return {
                "xyz": torch.empty(0, 3, device=device),
                "rot": torch.empty(0, 4, device=device),
                "scale": torch.empty(0, 3, device=device),
                "opacity": torch.empty(0, 1, device=device),
                "sem": torch.empty(0, sem_dim, device=device),
            }

        merged: Dict[str, Tensor] = {}
        for key in render_keys:
            tensors = [p[key] for p in parts if key in p]
            if tensors:
                merged[key] = torch.cat(tensors, dim=0)

        return merged

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def get_num_static_points(self) -> int:
        """全局静态高斯数量。"""
        if not self.global_static_gs or self.global_static_gs.get("xyz") is None:
            return 0
        return self.global_static_gs["xyz"].shape[0]

    def get_num_seen_voxels(self) -> int:
        """已见全局体素数量。"""
        return self.global_occ_map.num_seen

    def reset(self) -> None:
        """重置全局状态（切换场景时调用）。"""
        self.global_static_gs = {}
        self.global_occ_map.reset()
        self._current_timestamp = 0.0

    def state_dict(self) -> Dict[str, Tensor]:
        """返回状态字典用于保存。"""
        state: Dict[str, Tensor] = {
            "_current_timestamp": torch.tensor([self._current_timestamp]),
        }
        for key, val in self.global_static_gs.items():
            if val is not None:
                state[f"global_static_gs.{key}"] = val
        return state

    def load_state_dict(self, state: Dict[str, Tensor]) -> None:
        """从状态字典恢复。"""
        self._current_timestamp = state["_current_timestamp"].item()
        self.global_static_gs = {}
        for key, val in state.items():
            if key.startswith("global_static_gs."):
                map_key = key[len("global_static_gs."):]
                self.global_static_gs[map_key] = val


SceneAggregator = GlobalSceneManager
