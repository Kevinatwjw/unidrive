"""
用于存储与 NuScenes 数据集、LiDAR 传感器参数以及坐标系转换相关的常量。
它通常用于 3D 目标检测（如 OpenPCDet）或 Occupancy（体素占用）预测项目。
"""

from collections import defaultdict
import numpy as np
# 定义了 32 线激光雷达每一根线（Channel ID 0-31）对应的垂直仰角 (Elevation Angle)。
VELODYNE_HDL32E_ELEVATION_MAPPING = dict(zip(np.arange(32), tuple(np.linspace(-30.67, 10.67, 32))))

MAX_RELECTANCE_VALUE = 255.0        # 反射率最大值（归一化用）
LIDAR_FREQUENCY = 20.0              # 采集频率 20Hz (即每秒20帧，每帧间隔0.05s)
LIDAR_CHANNELS = 32                 # 激光雷达线数
ALLOWED_RIGID_CLASSES = ( # 刚体类别（车、摩托等，形状不随时间改变）
    "vehicle.car",
    "vehicle.bicycle",
    "vehicle.motorcycle",
    "vehicle.bus",
    "vehicle.bus",
    "vehicle.truck",
    "vehicle.trailer",
    "movable_object.pushable_pullable",
)
ALLOWED_DEFORMABLE_CLASSES = ("human.pedestrian",) # 形变体类别（行人，形状会变）

TRACKING_TO_GT_CLASSNAME_MAPPING = {
    "pedestrian": "human.pedestrian",
    "bicycle": "vehicle.bicycle",
    "motorcycle": "vehicle.motorcycle",
    "car": "vehicle.car",
    "bus": "vehicle.bus",
    "truck": "vehicle.truck",
    "trailer": "vehicle.truck",
}
# Nuscenes defines actor coordinate system as x-forward, y-left, z-up
# But we want to use x-right, y-forward, z-up
# So we need to rotate the actor coordinate system by 90 degrees around z-axis 它表示绕 Z 轴顺时针旋转 90 度。
WLH_TO_LWH = np.array(
    [
        [0, 1.0, 0, 0],
        [-1.0, 0, 0, 0],
        [0, 0, 1.0, 0],
        [0, 0, 0, 1.0],
    ]
)
HORIZONTAL_BEAM_DIVERGENCE = 0.00333333333  # radians, given as 4 inches at 100 feet 水平波束发散角 (用于仿真或高精度建模)
VERTICAL_BEAM_DIVERGENCE = 0.00166666666  # radians, given as 2 inches at 100 feet 垂直波束发散角

NUSCENES_ELEVATION_MAPPING = {
    "LIDAR_TOP": VELODYNE_HDL32E_ELEVATION_MAPPING,
}
NUSCENES_AZIMUTH_RESOLUTION = {
    "LIDAR_TOP": 1 / 3.0,
}
NUSCENES_SKIP_ELEVATION_CHANNELS = {
    "LIDAR_TOP": (
        0,
        1,
    )
}
AVAILABLE_CAMERAS = ( # 6个环视相机
    "FRONT",
    "FRONT_LEFT",
    "FRONT_RIGHT",
    "BACK",
    "BACK_LEFT",
    "BACK_RIGHT",
)
CAMERA_TO_BOTTOM_RIGHT_CROP = {  # 图像裁剪参数
    "FRONT": (0, 0),
    "FRONT_LEFT": (0, 0),
    "FRONT_RIGHT": (0, 0),
    "BACK": (80, 0),
    "BACK_LEFT": (0, 0),
    "BACK_RIGHT": (0, 0),
}
SEQ_CAMERA_TO_BOTTOM_RIGHT_CROP = defaultdict(lambda: CAMERA_TO_BOTTOM_RIGHT_CROP) # 特殊场景处理
"""
注意 scene-0164 被单独列出。这通常是因为该场景采集时相机标定发生了漂移，或者图像底部出现了遮挡
（如车牌、保险杠），需要在预处理时裁掉更多像素（80 + 66），防止模型学习到无关特征。
"""
SEQ_CAMERA_TO_BOTTOM_RIGHT_CROP["scene-0164"] = {
    "FRONT": (0, 0),
    "FRONT_LEFT": (0, 0),
    "FRONT_RIGHT": (0, 0),
    "BACK": (80 + 66, 0),
    "BACK_LEFT": (0, 0),
    "BACK_RIGHT": (0, 0),
}

DEFAULT_IMAGE_HEIGHT = 900
DEFAULT_IMAGE_WIDTH = 1600

DUMMY_DISTANCE_VALUE = 2e3

# 相机内参矩阵 (3x3)
CAM_FRONT_INTRINSIC = np.array([[1.26641720e+03, 0.00000000e+00, 8.16267020e+02],
       [0.00000000e+00, 1.26641720e+03, 4.91507066e+02],
       [0.00000000e+00, 0.00000000e+00, 1.00000000e+00]])

# 相机外参矩阵 (3x3 旋转矩阵)
CAM_FRONT_EXTRINSIC = np.array([[ 0.9999401 , -0.00841551, -0.0069986 ],
                            [ 0.00745669,  0.05569509,  0.99841998],
                            [-0.00801243, -0.99841236,  0.05575451]])