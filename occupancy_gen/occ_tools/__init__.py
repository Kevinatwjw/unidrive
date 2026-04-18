"""
Utilities for processing occupancy ground-truth.

This package is used to:
- 读取 / 处理 nuscenes-occupancy GT 体素
- 区分静态 / 动态体素
- 融合同一帧来自不同来源的 occ.npz
- 生成自车占据体素

代码风格尽量与 `occupancy_gen` 其它模块保持一致。
"""

from .occ_gt_utils import (  # noqa: F401
    DYNAMIC_LABEL_IDS,
    EMPTY_LABEL_ID,
    STATIC_LABEL_IDS,
    merge_occ_list,
    merge_static_and_dynamic,
    split_static_and_dynamic,
    generate_ego_car_points,
)

