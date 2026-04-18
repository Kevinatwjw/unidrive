"""
定义全链路统一的语义标准、颜色映射及动静分离逻辑。
"""

import torch
import numpy as np

class SemanticConfig:
    # -------------------------------------------------------------------------
    # 1. 语义类别映射 (20 Classes + Sky)
    # -------------------------------------------------------------------------
    NUM_CLASSES = 20
    
    # Label ID -> Name
    LABEL_NAMES = {
        0: 'noise',
        1: 'barrier',
        2: 'bicycle',
        3: 'bus',
        4: 'car',
        5: 'construction_vehicle',
        6: 'motorcycle',
        7: 'pedestrian',
        8: 'traffic_cone',
        9: 'trailer',
        10: 'truck',
        11: 'driveable_surface',
        12: 'other_flat',
        13: 'sidewalk',
        14: 'terrain',
        15: 'manmade',
        16: 'vegetation',
        # 注意：原始 empty(17) 在渲染管线中被映射为 noise(0)
        # 以下 17-19 是 BEV 替换后的新语义（replace_occ_grid_with_bev）
        17: 'ped_crossing',      # [BEV Replace] 人行横道 (原 bev_idx=1)
        18: 'road_divider',      # [BEV Replace] 道路分隔线 (原 bev_idx=5)
        19: 'lane_divider',      # [BEV Replace] 车道分隔线 (原 bev_idx=6)
    }

    # -------------------------------------------------------------------------
    # 2. 动静分离定义 (Dynamic Classes)
    # -------------------------------------------------------------------------
    # 这些物体在构建全局地图时会被剔除
    # 动态物体类别 ID 集合
    # 包含: bicycle(2), bus(3), car(4), const_veh(5), motorcycle(6), 
    #       pedestrian(7), trailer(9), truck(10)
    # 注意: barrier(1) 和 traffic_cone(8) 通常视为静态背景的一部分，
    # 但如果需要它们可移动，也可以加入此处。
    DYNAMIC_CLASS_IDS = {2, 3, 4, 5, 6, 7, 9, 10}

    # -------------------------------------------------------------------------
    # 3. 可视化配色 (RGB)
    # -------------------------------------------------------------------------
    COLOR_MAP = {
        0:  [0, 0, 0],         # noise (black)
        1:  [112, 128, 144],   # barrier (slate gray)
        2:  [220, 20, 60],     # bicycle (crimson)
        3:  [255, 127, 80],    # bus (coral)
        4:  [255, 158, 0],     # car (orange)
        5:  [233, 150, 122],   # construction_vehicle (dark salmon)
        6:  [255, 61, 99],     # motorcycle (red)
        7:  [0, 0, 230],       # pedestrian (blue)
        8:  [47, 79, 79],      # traffic_cone (dark slate gray)
        9:  [255, 140, 0],     # trailer (dark orange)
        10: [255, 99, 71],     # truck (tomato)
        11: [0, 207, 191],     # driveable_surface (nuScenes teal)
        12: [175, 5, 139],     # other_flat (purple)
        13: [75, 0, 75],       # sidewalk (dark purple)
        14: [112, 180, 60],    # terrain (green)
        15: [222, 184, 135],   # manmade (burlywood)
        16: [0, 175, 0],       # vegetation (green)
        17: [135, 206, 235],   # ped_crossing (sky blue)
        18: [100, 149, 237],   # road_divider (cornflower blue)
        19: [70, 130, 180],    # lane_divider (steel blue)
    }

    @classmethod
    def get_dynamic_mask(cls, semantic_tensor: torch.Tensor) -> torch.Tensor:
        """生成动静分离掩码 (True = 动态物体)"""
        device = semantic_tensor.device
        dynamic_ids = torch.tensor(list(cls.DYNAMIC_CLASS_IDS), device=device)
        return torch.isin(semantic_tensor, dynamic_ids)

    @classmethod
    def to_rgb(cls, semantic_tensor: torch.Tensor) -> np.ndarray:
        """语义 ID 转 RGB 颜色"""
        if isinstance(semantic_tensor, torch.Tensor):
            idx = semantic_tensor.cpu().numpy()
        else:
            idx = semantic_tensor
            
        colors = np.zeros((idx.shape[0], 3), dtype=np.uint8)
        for cls_id, color in cls.COLOR_MAP.items():
            mask = (idx == cls_id)
            if np.any(mask):
                colors[mask] = color
        return colors