"""全局 OCC 地图 — Novelty Masking 的核心数据结构。

维护一个稀疏的全局坐标集合，记录已经生成过高斯的绝对物理坐标。
当新帧到来时，通过 ego2global 变换将当前帧体素投影到全局坐标系，
查询哪些体素是"第一次出现 (Novel)"的。

设计参考:
- DGGT inference.py: 静态高斯跨帧累积（无空间去重，依赖 alpha_t）
- StreetGaussians: 背景在全局坐标系下管理
- UniScene save_bev_layout.py: ego2global 来自 pkl metadata

与 DGGT 的区别: DGGT 不做空间去重，所有帧的静态高斯简单拼接，
依赖 alpha_t 时间衰减来"软淡化"远时间帧的高斯。这在长序列下
会导致内存爆炸。我们在 OCC 层面做"硬去重"，仅对 Novel 区域
生成新高斯，从根本上控制静态高斯总量。

坐标系约定:
- OCC 网格: ego-centric, origin=(-40, -40, -1), voxel_size=0.4, shape=(200,200,16)
- 全局坐标: NuScenes world frame, 通过 ego2global [4, 4] 变换
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import torch
from torch import Tensor

logger = logging.getLogger(__name__)


class GlobalOccMap:
    """稀疏全局 OCC 地图，用于体素级 Novelty 查询。

    内部使用 ``set[tuple[int, int, int]]`` 存储已见全局体素索引，
    比稠密 BitMap ``np.zeros(shape, dtype=bool)`` 更节省内存，
    且不受固定边界限制（可处理任意长度的轨迹）。

    性能特征:
    - 查询: O(N) 平均时间（哈希集合查找）
    - 内存: 每个已见体素 ~80 bytes (Python set of tuple)
    - 200m x 200m 区域 ≈ 500x500x16 = 4M 体素 → ~320 MB（最坏情况）
    - 实际场景远小于此（仅表面体素占 ~5-15%）
    """

    def __init__(
        self,
        voxel_size: float = 0.4,
        occ_origin: tuple[float, float, float] = (-40.0, -40.0, -1.0),
    ) -> None:
        """初始化全局 OCC 地图。

        Args:
            voxel_size: 体素物理尺寸（米），与 OCC 网格一致。
            occ_origin: ego-centric OCC 网格原点 (x, y, z)。
        """
        self.voxel_size = voxel_size
        self.occ_origin = np.array(occ_origin, dtype=np.float64)
        self._seen: set[tuple[int, int, int]] = set()

    @property
    def num_seen(self) -> int:
        """已见全局体素数量。"""
        return len(self._seen)

    def query_novelty(
        self,
        ego_coords: np.ndarray,
        ego2global: np.ndarray,
    ) -> np.ndarray:
        """查询哪些 ego-centric 体素在全局地图中是 Novel 的。

        流程:
        1. ego 体素索引 → ego 物理坐标 (米)
        2. ego 物理坐标 → global 物理坐标 (via ego2global)
        3. global 物理坐标 → global 体素索引 (量化)
        4. 查询 self._seen 集合

        Args:
            ego_coords: ego-centric 体素索引 [N, 3]，int32。
            ego2global: ego→global 变换矩阵 [4, 4]，float64。

        Returns:
            novel_mask: bool 数组 [N]，True = 该体素在全局首次出现。
        """
        if ego_coords.shape[0] == 0:
            return np.zeros(0, dtype=bool)

        ego_xyz = self._coords_to_physical(ego_coords)
        global_xyz = self._transform_points(ego_xyz, ego2global)
        global_idx = self._physical_to_global_index(global_xyz)

        novel = np.array(
            [tuple(gi) not in self._seen for gi in global_idx],
            dtype=bool,
        )
        return novel

    def query_novelty_torch(
        self,
        ego_coords: Tensor,
        ego2global: Tensor,
    ) -> Tensor:
        """Torch 接口的 novelty 查询。

        Args:
            ego_coords: [N, 3] int tensor (ego 体素索引)。
            ego2global: [4, 4] float tensor。

        Returns:
            novel_mask: [N] bool tensor。
        """
        device = ego_coords.device
        novel_np = self.query_novelty(
            ego_coords.cpu().numpy(),
            ego2global.cpu().double().numpy(),
        )
        return torch.from_numpy(novel_np).to(device)

    def mark_seen(
        self,
        ego_coords: np.ndarray,
        ego2global: np.ndarray,
        mask: Optional[np.ndarray] = None,
    ) -> int:
        """将指定体素标记为"已见"。

        Args:
            ego_coords: ego-centric 体素索引 [N, 3]。
            ego2global: ego→global 变换矩阵 [4, 4]。
            mask: 可选 bool 掩码 [N]，仅标记 True 的体素。

        Returns:
            新增的已见体素数量。
        """
        if ego_coords.shape[0] == 0:
            return 0

        if mask is not None:
            ego_coords = ego_coords[mask]

        if ego_coords.shape[0] == 0:
            return 0

        ego_xyz = self._coords_to_physical(ego_coords)
        global_xyz = self._transform_points(ego_xyz, ego2global)
        global_idx = self._physical_to_global_index(global_xyz)

        before = len(self._seen)
        self._seen.update(tuple(gi) for gi in global_idx)
        added = len(self._seen) - before

        if added > 0:
            logger.debug(
                "GlobalOccMap: marked %d new voxels (total: %d)",
                added, len(self._seen),
            )
        return added

    def mark_seen_torch(
        self,
        ego_coords: Tensor,
        ego2global: Tensor,
        mask: Optional[Tensor] = None,
    ) -> int:
        """Torch 接口的 mark_seen。"""
        mask_np = mask.cpu().numpy() if mask is not None else None
        return self.mark_seen(
            ego_coords.cpu().numpy(),
            ego2global.cpu().double().numpy(),
            mask_np,
        )

    def reset(self) -> None:
        """清空全局地图。"""
        self._seen.clear()

    def _coords_to_physical(self, coords: np.ndarray) -> np.ndarray:
        """体素索引 → 物理坐标（体素中心）。"""
        return (coords.astype(np.float64) + 0.5) * self.voxel_size + self.occ_origin

    def _physical_to_global_index(self, xyz: np.ndarray) -> np.ndarray:
        """物理坐标 → 全局体素索引（向下取整量化）。"""
        return np.floor(xyz / self.voxel_size).astype(np.int64)

    @staticmethod
    def _transform_points(
        pts: np.ndarray, transform: np.ndarray,
    ) -> np.ndarray:
        """齐次坐标变换 [N, 3] x [4, 4] → [N, 3]。"""
        ones = np.ones((pts.shape[0], 1), dtype=pts.dtype)
        pts_h = np.hstack([pts, ones])  # [N, 4]
        transformed = (transform @ pts_h.T).T[:, :3]  # [N, 3]
        return transformed
