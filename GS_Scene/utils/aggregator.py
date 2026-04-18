"""场景聚合器 — 流式推理核心管理器。

动静建模架构（DGGT 对齐）：
- 最终动静判断：完全由模型预测的 dyn_prob 驱动（可微软分类）
- decode_mask 调度：仅作为算力管理工具，不影响最终动静判断
  · novel 体素（全局首次）→ 必须解码（补静态池）
  · movable 语义类 → 调度先验，每帧解码（减少漏检）
  · dyn_prob 历史缓存 → warmup 后逐步接管调度主力
  · exploration → 随机小比例，防动态突然出现时漏解码
  · 硬预算 max_decode_voxels → 永不爆显存

时间衰减策略（DGGT alpha_t 对齐）：
- gamma head（学习型）：多帧训练时参与梯度路径
- recency_opacity_decay（启发式）：单帧 / 推理时的 fallback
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

# ---------------------------------------------------------------------------
# Decode scheduling prior（仅用于 compute_decode_mask 调度，不参与动静判断）
#
# NuScenes OCC 语义 ID（SurroundOcc / Occ3D 格式）:
#   0:free  1:barrier  2:bicycle  3:bus  4:car  5:construction_vehicle
#   6:motorcycle  7:pedestrian  8:traffic_cone  9:trailer  10:truck
#   11:driveable_surface  12:other_flat  13:sidewalk  14:terrain
#   15:manmade  16:vegetation
#
# Movable 类（可能动态）→ 每帧都进 decoder，确保动态不漏帧
# 静态类（建筑/路面/植被等）→ 只 novel 时解码一次 + exploration
# ---------------------------------------------------------------------------
_SCHED_DYNAMIC_SEM_IDS: frozenset[int] = frozenset({2, 3, 4, 5, 6, 7, 9, 10})


# ---------------------------------------------------------------------------
# 学习型时间衰减（DGGT alpha_t）
# ---------------------------------------------------------------------------

def temporal_opacity_decay(
    t_render: Tensor,
    t_source: Tensor,
    opacity: Tensor,
    gamma: Tensor,
    gamma_floor: float = 0.1,
) -> Tensor:
    """DGGT-style alpha_t: 可微分时间衰减。

    公式（与 DGGT train.py line 161-163 一致）:
        sigma = ln(gamma_floor) / (gamma^2 + eps)
        conf  = exp(sigma * (t_source - t_render)^2)
        opacity' = opacity * conf

    梯度路径（多帧训练）:
        rendering_loss → opacity' → conf → gamma → conf head

    Args:
        t_render:    当前渲染帧的时间戳，标量或 [1]。
        t_source:    每个高斯的源帧时间戳 [N] 或 [N, 1]。
        opacity:     基础不透明度 [N, 1]。
        gamma:       网络预测的 lifespan confidence [N, 1]。
        gamma_floor: 衰减下限（DGGT 使用 0.1）。

    Returns:
        时间衰减后的不透明度 [N, 1]，保持梯度。
    """
    return opacity * temporal_confidence_gate(t_render, t_source, gamma, gamma_floor)


def temporal_confidence_gate(
    t_render: Tensor,
    t_source: Tensor,
    gamma: Tensor,
    gamma_floor: float = 0.1,
) -> Tensor:
    """DGGT-style temporal confidence gate（不修改 alpha head）。"""
    if t_source.dim() == 1:
        t_source = t_source.unsqueeze(-1)
    sigma = math.log(gamma_floor) / (gamma ** 2 + 1e-6)
    return torch.exp(sigma * (t_source - t_render) ** 2)


def compute_lifespan_loss(gamma: Tensor) -> Tensor:
    """Lifespan 正则化：鼓励长寿命（静态场景先验）。

    公式（与 DGGT train.py line 201 一致）:
        L = mean(|1 / gamma|)

    gamma 越大 → 衰减越慢 → 越"长寿"。
    正则项惩罚过快衰减，对应"大多数场景是静态的"先验。

    Args:
        gamma: lifespan confidence [N, 1] 或 [N]。

    Returns:
        标量 loss。
    """
    return torch.abs(1.0 / (gamma + 1e-6)).mean()


# ---------------------------------------------------------------------------
# 启发式时间衰减（单帧训练 / 推理 fallback）
# ---------------------------------------------------------------------------

def recency_opacity_decay(
    t_current: float,
    t_birth: Tensor,
    opacity: Tensor,
    half_life: float = 20.0,
    min_opacity: float = 0.01,
) -> Tensor:
    """基于时间新鲜度的指数衰减（不需要学习型参数）。

    公式:
        decay = exp(-ln(2) / half_life * |t_current - t_birth|)
        opacity' = clamp(opacity * decay, min_opacity)

    与 DGGT alpha_t 的区别:
    - DGGT: sigma 由网络预测的 gamma 决定（可学习）
    - 本方案: sigma 由超参 half_life 决定（纯几何先验）

    Args:
        t_current:   当前帧时间戳。
        t_birth:     每个高斯的出生时间 [N, 1]。
        opacity:     原始不透明度 [N, 1]。
        half_life:   半衰期（秒）。
        min_opacity: 衰减下限。

    Returns:
        衰减后的不透明度 [N, 1]。
    """
    if t_birth.dim() == 1:
        t_birth = t_birth.unsqueeze(-1)
    decay = torch.exp(-math.log(2.0) / half_life * (t_current - t_birth).abs())
    return torch.clamp(opacity * decay, min=min_opacity)


# ---------------------------------------------------------------------------
# GlobalSceneManager — 流式推理核心
# ---------------------------------------------------------------------------

class GlobalSceneManager(nn.Module):
    """全局场景管理器 — 流式推理核心。

    职责:
    1. GlobalOccMap: 追踪已见全局体素坐标（novelty masking）
    2. compute_decode_mask: 基于预算的体素调度（不参与动静判断）
    3. 动态体素缓存: 用历史 dyn_prob 反哺下一帧调度（无语义硬规则）
    4. 全局静态高斯池: 累积静态高斯，跨帧复用
    5. 时间衰减 + 剪枝: DGGT gamma 学习型（可用时）或启发式衰减

    decode_mask 调度公式:
        decode = novel ∪ sched_dynamic ∪ cached_dynamic ∪ exploration
        再施加 max_decode_voxels 硬预算

    关键区分:
    - 调度（compute_decode_mask）: 使用 sem_ids + 历史 dyn_prob cache，决定算力分配
    - 判断（update / render）: 完全由当帧模型输出的 dyn_prob 驱动，sem_ids 不参与

    使用流程（每帧）:
        1. decode_mask, novel_mask = manager.compute_decode_mask(coords, sem_ids, ego2global)
        2. raw_outputs = model(..., decode_mask=decode_mask)
        3. gs_dict = gaussian_adapter(raw_outputs, decode_coords)
        4. merged_gs = manager.update(gs_dict, coords_decode, timestamp, ego2global)
    """

    def __init__(
        self,
        voxel_size: float = 0.4,
        occ_origin: tuple[float, float, float] = (-40.0, -40.0, -1.0),
        half_life: float = 20.0,
        prune_threshold: float = 0.01,
        max_decode_voxels: int = 8192,
        dyn_cache_tau: float = 0.4,
        dyn_cache_ttl_frames: int = 3,
        exploration_ratio: float = 0.02,
    ) -> None:
        """
        Args:
            voxel_size:          体素物理尺寸（米）。
            occ_origin:          OCC 网格原点。
            half_life:           启发式时间衰减半衰期（秒），无 gamma 时使用。
            prune_threshold:     不透明度剪枝阈值。
            max_decode_voxels:   每帧最多解码体素数（硬预算，防显存爆炸）。
            dyn_cache_tau:       voxel_dyn_prob 超过此值写入动态缓存（调度用）。
            dyn_cache_ttl_frames: 动态缓存条目保留帧数（过期后淘汰）。
            exploration_ratio:   从非 novel、非 cached 体素中随机探索的比例。
        """
        super().__init__()

        self.voxel_size = voxel_size
        self.half_life = half_life
        self.prune_threshold = prune_threshold
        self.max_decode_voxels = max_decode_voxels
        self.dyn_cache_tau = dyn_cache_tau
        self.dyn_cache_ttl_frames = dyn_cache_ttl_frames
        self.exploration_ratio = exploration_ratio

        self.global_occ_map = GlobalOccMap(voxel_size=voxel_size, occ_origin=occ_origin)
        self.global_static_gs: Dict[str, Optional[Tensor]] = {}
        self._current_timestamp: float = 0.0
        self._frame_count: int = 0

        # 动态体素缓存: global_voxel_key → (dyn_score, last_frame_idx)
        # 仅用于 decode_mask 调度，不参与动静判断
        self._dyn_voxel_cache: dict[tuple[int, int, int], tuple[float, int]] = {}

    # ------------------------------------------------------------------
    # Phase 1: decode_mask 调度（model forward 之前）
    # ------------------------------------------------------------------

    def compute_decode_mask(
        self,
        coords: Tensor,
        sem_ids: Tensor,
        ego2global: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """计算每帧的 decode_mask（纯算力调度，不影响最终动静判断）。

        策略（优先级从高到低）:
        1. novel 体素: 全局首次出现 → 必须解码（补静态池）
        2. sched_dynamic: movable 语义类（sem_ids ∈ _SCHED_DYNAMIC_SEM_IDS）→ 每帧解码
        3. cached_dynamic: 历史 dyn_prob > tau 的体素 → warmup 后接管主力
        4. exploration: 从剩余体素中随机采样（防止突然出现的动态永远漏掉）
        5. 硬预算: max_decode_voxels，超过则按优先级随机下采样

        注意: sem_ids 只用于"哪些体素值得每帧解码"的调度先验，
              最终动静判断仍由 update() 中的 dyn_prob 决定。

        Args:
            coords:      体素索引 [N, 3]（ego frame）。
            sem_ids:     体素语义 ID [N]（调度先验，非最终判断）。
            ego2global:  ego→global 变换 [4, 4]。

        Returns:
            decode_mask:       [N] bool，本帧需要解码的体素。
            novel_static_mask: [N] bool，novel 体素（用于 mark_seen）。
        """
        N = coords.shape[0]
        device = coords.device

        # 1. Novel mask（全局首次出现）
        novel_mask = self.global_occ_map.query_novelty_torch(coords, ego2global)

        # 2. Movable 语义类（decode 调度先验）
        sched_dynamic_mask = torch.zeros(N, dtype=torch.bool, device=device)
        for sid in _SCHED_DYNAMIC_SEM_IDS:
            sched_dynamic_mask |= (sem_ids == sid)

        # 3. 历史 dyn_prob 缓存（warmup 后逐步接管主力）
        cached_dynamic_mask = self._query_dyn_cache(coords, ego2global)

        # 4. 合并基础 decode 集合
        base_mask = novel_mask | sched_dynamic_mask | cached_dynamic_mask

        # 5. Exploration: 从剩余体素随机采样，防止漏检
        if self.exploration_ratio > 0:
            remaining = (~base_mask).nonzero(as_tuple=False).squeeze(1)
            n_explore = max(1, int(len(remaining) * self.exploration_ratio))
            if remaining.numel() > 0 and n_explore > 0:
                perm = torch.randperm(remaining.numel(), device=device)[:n_explore]
                explore_idx = remaining[perm]
                base_mask = base_mask.clone()
                base_mask[explore_idx] = True

        # 6. 硬预算：超出则按优先级随机下采样
        decode_mask = self._apply_budget(base_mask, novel_mask, device)

        logger.debug(
            "decode_mask: %d/%d (novel=%d sched_dyn=%d cached_dyn=%d)",
            decode_mask.sum().item(), N,
            novel_mask.sum().item(),
            sched_dynamic_mask.sum().item(),
            cached_dynamic_mask.sum().item(),
        )

        return decode_mask, novel_mask

    def _query_dyn_cache(self, coords: Tensor, ego2global: Tensor) -> Tensor:
        """查询动态缓存，返回 per-voxel bool mask。"""
        if not self._dyn_voxel_cache:
            return torch.zeros(coords.shape[0], dtype=torch.bool, device=coords.device)

        keys = self._coords_to_global_keys(coords, ego2global)
        mask = torch.zeros(coords.shape[0], dtype=torch.bool, device=coords.device)
        for i, key in enumerate(keys):
            if key in self._dyn_voxel_cache:
                _, last_frame = self._dyn_voxel_cache[key]
                if self._frame_count - last_frame <= self.dyn_cache_ttl_frames:
                    mask[i] = True
        return mask

    def _apply_budget(
        self, base_mask: Tensor, novel_mask: Tensor, device: torch.device
    ) -> Tensor:
        """施加 max_decode_voxels 硬预算，保证 novel 优先保留。"""
        n_decode = int(base_mask.sum().item())
        if n_decode <= self.max_decode_voxels:
            return base_mask

        decode_idx = base_mask.nonzero(as_tuple=False).squeeze(1)
        novel_sub = novel_mask[decode_idx]
        novel_pos = decode_idx[novel_sub]
        non_novel_pos = decode_idx[~novel_sub]

        # novel 优先全保留
        n_novel = novel_pos.numel()
        n_extra = max(0, self.max_decode_voxels - n_novel)

        if n_extra > 0 and non_novel_pos.numel() > 0:
            perm = torch.randperm(non_novel_pos.numel(), device=device)[:n_extra]
            keep_idx = torch.cat([novel_pos, non_novel_pos[perm]], dim=0)
        else:
            perm = torch.randperm(novel_pos.numel(), device=device)[:self.max_decode_voxels]
            keep_idx = novel_pos[perm]

        result = torch.zeros_like(base_mask)
        result[keep_idx] = True
        return result

    def _coords_to_global_keys(
        self, coords: Tensor, ego2global: Tensor
    ) -> list[tuple[int, int, int]]:
        """将 ego 体素坐标转换为全局 voxel key（整型元组，用于缓存索引）。"""
        xyz = coords.float() * self.voxel_size  # ego 物理坐标
        xyz_h = torch.cat([xyz, torch.ones(xyz.shape[0], 1, device=xyz.device)], dim=1)
        xyz_global = (ego2global @ xyz_h.T).T[:, :3]
        quantized = (xyz_global / self.voxel_size).round().long()
        return [
            (int(q[0]), int(q[1]), int(q[2]))
            for q in quantized
        ]

    # ------------------------------------------------------------------
    # Phase 2: 更新全局状态（model forward + adapter 之后）
    # ------------------------------------------------------------------

    def update(
        self,
        new_gs: Dict[str, Tensor],
        coords_decode: Tensor,
        timestamp: float,
        ego2global: Tensor,
        novel_mask_decode: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        """更新全局状态，返回当前帧合并高斯。

        动静判断完全由 new_gs["dyn_prob"] 驱动（DGGT dynamic_conf 对齐）：
        - dyn_prob ≥ 0.5 → 动态：保留在 ego 系，不进静态池
        - dyn_prob < 0.5 → 静态：ego→global 追加到全局池

        同时将 voxel_dyn_prob 写入调度缓存，供下帧 compute_decode_mask 使用。

        Args:
            new_gs:           GaussianAdapter 输出 [M, ...]，必须包含 dyn_prob。
            coords_decode:    被解码体素的 ego 坐标 [N_decode, 3]。
            timestamp:        当前帧时间戳。
            ego2global:       ego→global [4, 4]。
            novel_mask_decode: [N_decode] bool，novel 体素（用于 mark_seen）。

        Returns:
            merged_gs: 合并后的高斯字典（静态池 + 动态）。
        """
        self._current_timestamp = timestamp
        self._frame_count += 1
        device = new_gs["xyz"].device

        if "dyn_prob" not in new_gs:
            raise KeyError(
                "Missing 'dyn_prob' in new_gs. "
                "Dynamic/static is driven by dyn_prob only; "
                "ensure dyn_head outputs dyn_logits and adapter computes dyn_prob."
            )

        N_decode = coords_decode.shape[0]
        if N_decode == 0:
            return self._merge_for_rendering({}, ego2global, device)

        K = max(int(new_gs["dyn_prob"].shape[0] // N_decode), 1)

        # 聚合 Gaussian-level dyn_prob → voxel-level（对 K 个 query 取 mean）
        voxel_dyn_prob = (
            new_gs["dyn_prob"].squeeze(-1).view(N_decode, K).mean(dim=-1)
        )
        dynamic_mask_voxel = voxel_dyn_prob > 0.5
        static_mask_voxel = ~dynamic_mask_voxel

        # 写入动态缓存（供下帧调度使用）
        self._update_dyn_cache(coords_decode, voxel_dyn_prob, ego2global)
        # 淘汰过期缓存条目
        self._evict_dyn_cache()

        # 静态高斯 → ego→global → 追加到全局池
        with torch.no_grad():
            pool_mask_voxel = (
                novel_mask_decode if novel_mask_decode is not None else static_mask_voxel
            )
            static_gs_mask = pool_mask_voxel.unsqueeze(1).expand(-1, K).reshape(-1)
            static_gs = {k: v[static_gs_mask] for k, v in new_gs.items()}
            if static_gs["xyz"].shape[0] > 0:
                self._append_static(self._ego_to_global_gs(static_gs, ego2global), timestamp)

            if novel_mask_decode is not None:
                self.global_occ_map.mark_seen_torch(coords_decode, ego2global, novel_mask_decode)

        # 动态高斯 → 保留在 ego 坐标系
        dynamic_gs_mask = dynamic_mask_voxel.unsqueeze(1).expand(-1, K).reshape(-1)
        dynamic_gs = {k: v[dynamic_gs_mask] for k, v in new_gs.items()}

        return self._merge_for_rendering(dynamic_gs, ego2global, device)

    def _update_dyn_cache(
        self, coords_decode: Tensor, voxel_dyn_prob: Tensor, ego2global: Tensor
    ) -> None:
        """将本帧 voxel_dyn_prob > tau 的体素写入调度缓存。"""
        keys = self._coords_to_global_keys(coords_decode, ego2global)
        probs = voxel_dyn_prob.cpu().tolist()
        for key, prob in zip(keys, probs):
            if prob > self.dyn_cache_tau:
                self._dyn_voxel_cache[key] = (prob, self._frame_count)

    def _evict_dyn_cache(self) -> None:
        """淘汰超过 TTL 的缓存条目（防止过期动态体素永远占用预算）。"""
        expired = [
            k for k, (_, frame) in self._dyn_voxel_cache.items()
            if self._frame_count - frame > self.dyn_cache_ttl_frames
        ]
        for k in expired:
            del self._dyn_voxel_cache[k]

    # ------------------------------------------------------------------
    # Phase 3: 渲染辅助
    # ------------------------------------------------------------------

    def _ego_to_global_gs(self, gs: Dict[str, Tensor], ego2global: Tensor) -> Dict[str, Tensor]:
        """ego 坐标系高斯 → global 坐标系（参考 StreetGaussians）。"""
        from .geometry import points_ego_to_world, quat_ego_to_world
        gs_global = {k: v.clone() for k, v in gs.items()}
        gs_global["xyz"] = points_ego_to_world(gs["xyz"], ego2global)
        gs_global["rot"] = quat_ego_to_world(gs["rot"], ego2global)
        return gs_global

    def _global_to_ego_gs(self, gs: Dict[str, Tensor], ego2global: Tensor) -> Dict[str, Tensor]:
        """global 坐标系高斯 → ego 坐标系。"""
        from .geometry import invert_transform, points_world_to_ego, quat_world_to_ego
        world2ego = invert_transform(ego2global)
        gs_ego = {k: v.clone() for k, v in gs.items()}
        gs_ego["xyz"] = points_world_to_ego(gs["xyz"], world2ego)
        gs_ego["rot"] = quat_world_to_ego(gs["rot"], world2ego)
        return gs_ego

    def _append_static(self, new_static_global: Dict[str, Tensor], timestamp: float) -> None:
        """新的静态高斯（global 坐标）追加到全局池。"""
        device = new_static_global["xyz"].device
        num_new = new_static_global["xyz"].shape[0]
        t_birth = torch.full((num_new, 1), timestamp, device=device, dtype=torch.float32)

        if not self.global_static_gs or self.global_static_gs.get("xyz") is None:
            self.global_static_gs = {
                **{k: v.detach() for k, v in new_static_global.items()},
                "t_birth": t_birth,
            }
        else:
            for key in new_static_global:
                if key in self.global_static_gs:
                    self.global_static_gs[key] = torch.cat(
                        [self.global_static_gs[key], new_static_global[key].detach()], dim=0
                    )
            self.global_static_gs["t_birth"] = torch.cat(
                [self.global_static_gs["t_birth"], t_birth], dim=0
            )
        logger.debug("Static GS pool: +%d → total %d", num_new, self.global_static_gs["xyz"].shape[0])

    def _apply_temporal_decay_and_prune(self) -> None:
        """对全局静态池施加时间衰减并剪枝。

        DGGT 对齐:
        - 有 gamma（多帧模型输出）→ temporal_opacity_decay（可微，参与梯度）
        - 无 gamma → recency_opacity_decay（启发式，纯超参）

        与 DGGT 的一致性: gamma 在 DGGT 中对应 gs_conf（lifespan confidence），
        两者公式完全一致（sigma = ln(floor) / gamma^2）。
        """
        if not self.global_static_gs or self.global_static_gs.get("xyz") is None:
            return
        gs = self.global_static_gs
        if gs["xyz"].shape[0] == 0:
            return

        if "gamma" in gs and gs["gamma"] is not None:
            decayed_opacity = temporal_opacity_decay(
                t_render=torch.tensor(self._current_timestamp, device=gs["opacity"].device),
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
        gs["opacity"] = decayed_opacity[alive] if not alive.all() else decayed_opacity

    def _merge_for_rendering(
        self,
        dynamic_gs_ego: Dict[str, Tensor],
        ego2global: Tensor,
        device: torch.device,
    ) -> Dict[str, Tensor]:
        """合并静态池（global→ego）和动态高斯（ego），用于渲染。

        参考 DGGT inference.py: concat_list(static_gs_list, dynamic_gs_list)
        """
        self._apply_temporal_decay_and_prune()

        render_keys = ["xyz", "rot", "scale", "opacity", "sem"]
        parts: list[Dict[str, Tensor]] = []

        if (
            self.global_static_gs
            and self.global_static_gs.get("xyz") is not None
            and self.global_static_gs["xyz"].shape[0] > 0
        ):
            static_ego = self._global_to_ego_gs(self.global_static_gs, ego2global)
            parts.append({k: static_ego[k] for k in render_keys if k in static_ego})

        if dynamic_gs_ego.get("xyz") is not None and dynamic_gs_ego["xyz"].shape[0] > 0:
            valid = (dynamic_gs_ego["opacity"] > self.prune_threshold).squeeze(-1)
            if valid.any():
                parts.append({k: dynamic_gs_ego[k][valid] for k in render_keys if k in dynamic_gs_ego})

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
    # 工具方法
    # ------------------------------------------------------------------

    def get_num_static_points(self) -> int:
        if not self.global_static_gs or self.global_static_gs.get("xyz") is None:
            return 0
        return self.global_static_gs["xyz"].shape[0]

    def get_num_seen_voxels(self) -> int:
        return self.global_occ_map.num_seen

    def reset(self) -> None:
        """重置全局状态（切换场景时调用）。"""
        self.global_static_gs = {}
        self.global_occ_map.reset()
        self._current_timestamp = 0.0
        self._frame_count = 0
        self._dyn_voxel_cache.clear()

    def state_dict(self) -> Dict[str, Tensor]:
        state: Dict[str, Tensor] = {
            "_current_timestamp": torch.tensor([self._current_timestamp]),
        }
        for key, val in self.global_static_gs.items():
            if val is not None:
                state[f"global_static_gs.{key}"] = val
        return state

    def load_state_dict(self, state: Dict[str, Tensor]) -> None:
        self._current_timestamp = state["_current_timestamp"].item()
        self.global_static_gs = {}
        for key, val in state.items():
            if key.startswith("global_static_gs."):
                self.global_static_gs[key[len("global_static_gs."):]] = val
