import numpy as np
from shapely.geometry import Polygon, box
from shapely.affinity import rotate, translate
from nuscenes.map_expansion.map_api import NuScenesMap

class NuScenesSafetyAssessor:
    def __init__(self, nusc_dataroot, location, ego_size=(4.084, 1.730)):
        """
        初始化安全评估器
        :param nusc_dataroot: nuScenes 数据集根目录 (e.g. './data/nuscenes')
        :param location: 当前场景地点 (e.g., 'singapore-onenorth')
        :param ego_size: 自车尺寸 (length, width), 默认为 nuScenes Renault Zoe 尺寸
        """
        # 初始化地图 API (加载高精地图数据)
        self.nusc_map = NuScenesMap(dataroot=nusc_dataroot, map_name=location)
        self.ego_length, self.ego_width = ego_size
        
        # 定义属于“可行驶区域”的地图图层
        # road_segment: 路段, lane: 车道, intersection: 路口, drivable_area: 可行驶区域补丁
        self.drivable_layers = ['road_segment', 'lane', 'drivable_area', 'intersection', 'carpark_area']
        
        # 定义需要避让的动态障碍物类别关键词 (Semantic Filtering)
        self.obstacle_classes = ['vehicle', 'human', 'movable_object', 'cyclist']

    def _create_rotated_polygon(self, center, size, yaw_rad):
        """
        [几何核心] 创建一个带旋转角度的矩形 Polygon
        :param center: (x, y) 中心点坐标
        :param size: (length, width) 尺寸
        :param yaw_rad: 弧度制朝向 (逆时针为正)
        """
        cx, cy = center
        l, w = size
        # 1. 创建以原点 (0,0) 为中心的标准矩形
        poly = box(-l/2, -w/2, l/2, w/2)
        
        # 2. 旋转 (Shapely 旋转参数需注意单位，use_radians=True)
        # 注意：nuScenes 的 yaw 定义与 Shapely 默认旋转方向一致 (逆时针)
        poly = rotate(poly, yaw_rad, origin=(0, 0), use_radians=True)
        
        # 3. 平移到实际世界坐标位置
        poly = translate(poly, cx, cy)
        return poly

    def get_ego_polygon(self, pose_matrix):
        """
        根据 4x4 位姿矩阵生成自车的几何多边形 (Polygon)
        """
        # 提取平移 x, y
        x, y = pose_matrix[0, 3], pose_matrix[1, 3]
        
        # 从旋转矩阵 R 提取 Yaw 角
        # R = [[cos, -sin, ...], [sin, cos, ...], ...]
        # yaw = atan2(R[1,0], R[0,0])
        yaw = np.arctan2(pose_matrix[1, 0], pose_matrix[0, 0])
        
        return self._create_rotated_polygon((x, y), (self.ego_length, self.ego_width), yaw)

    def is_in_drivable_area(self, ego_polygon):
        """
        [地图检查] 检查自车是否完全在可行驶区域内。
        策略：检查车辆的四个角点是否都在 Drivable Layer 上。
        相比计算 Polygon Intersection，这种方法速度更快且足够精确，能防止车轮压线或掉出路面。
        """
        # 获取 Polygon 的外部坐标点 (通常是5个点，首尾闭合，取前4个即为角点)
        corners = list(ego_polygon.exterior.coords)[:4]
        
        for x, y in corners:
            # 查询该点坐标所在的地图图层 (API 返回该点下的所有图层 token)
            layers = self.nusc_map.layers_on_point(x, y)
            
            # 检查该点是否属于任一可行驶图层
            # 只要 layers 字典中包含 drivable_layers 中的任意一个 key，即视为在路面上
            on_road = any(layers.get(layer_name) for layer_name in self.drivable_layers)
            
            # 只要有一个角掉出路面，即视为不安全
            if not on_road:
                return False 
        return True

    def check_dynamic_collision(self, ego_polygon, gt_boxes, time_delta=0.0):
        """
        检查与动态障碍物的碰撞
        :param gt_boxes: SimpleBox 对象列表
        """
        # 安全缓冲距离 (米)
        safety_buffer = 0.2 
        ego_x = ego_polygon.centroid.x
        ego_y = ego_polygon.centroid.y

        for box in gt_boxes:
            # 1. 距离粗筛 (只计算 20 米内的物体)
            dist = np.hypot(ego_x - box.center[0], ego_y - box.center[1])
            if dist > 20.0:
                continue

            # 2. 预测未来位置 (基于速度)
            future_center_x = box.center[0]
            future_center_y = box.center[1]
            
            # SimpleBox.velocity 是 [vx, vy]
            if box.velocity is not None and not np.isnan(box.velocity[0]):
                future_center_x += box.velocity[0] * time_delta
                future_center_y += box.velocity[1] * time_delta

            # 3. 提取 Yaw (从 Quaternion)
            # box.orientation 是 pyquaternion.Quaternion 对象
            obs_yaw = box.orientation.yaw_pitch_roll[0]

            # 4. 构建障碍物多边形
            # SimpleBox.wlh = [width, length, height]
            # _create_rotated_polygon 期望的是 (length, width)
            # 所以这里必须交换顺序: 传入 (wlh[1], wlh[0])
            obs_len = box.wlh[1] + safety_buffer
            obs_wid = box.wlh[0] + safety_buffer
            
            obs_poly = self._create_rotated_polygon(
                (future_center_x, future_center_y), 
                (obs_len, obs_wid), 
                obs_yaw
            )

            # 5. 精确碰撞检测
            if ego_polygon.intersects(obs_poly):
                return False # 发生碰撞

        return True # 安全