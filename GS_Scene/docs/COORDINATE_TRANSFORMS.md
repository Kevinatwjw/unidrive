# 坐标系转换函数文档

本文档说明 `GS_Scene/utils/geometry.py` 中提供的坐标系转换函数。

## 坐标系约定

### 坐标系类型

- **Ego**: 自车坐标系（车辆中心，通常以车辆后轴中心为原点）
- **World/Global**: 世界坐标系（全局地图坐标系）
- **Camera**: 相机坐标系（相机中心，OpenCV 约定）
- **Sensor**: 传感器坐标系（通常等同于 Camera）

### OpenCV 相机坐标系约定

- **X 轴**: 向右
- **Y 轴**: 向下
- **Z 轴**: 向前（相机朝向）

## 函数分类

### 1. 矩阵操作

#### `invert_transform(mat)`
求 4x4 变换矩阵的逆矩阵。

```python
world2ego = invert_transform(ego2global)
```

#### `compose_transforms(a, b)`
组合两个变换矩阵：`a @ b`（先应用 b，再应用 a）。

```python
# 组合变换：先 ego2camera，再 ego2world
camera2world = compose_transforms(ego2global, invert_transform(ego2camera))
```

---

### 2. 点坐标转换

#### `points_ego_to_world(xyz_ego, ego2global)`
将点从 ego 坐标系转换到 world 坐标系。

```python
xyz_world = points_ego_to_world(xyz_ego, ego2global)  # [N, 3]
```

#### `points_world_to_ego(xyz_world, world2ego)`
将点从 world 坐标系转换到 ego 坐标系。

```python
xyz_ego = points_world_to_ego(xyz_world, world2ego)  # [N, 3]
```

#### `points_camera_to_world(xyz_camera, camera2world)`
将点从 camera 坐标系转换到 world 坐标系。

```python
xyz_world = points_camera_to_world(xyz_camera, camera2world)  # [N, 3]
```

#### `points_world_to_camera(xyz_world, world2camera)`
将点从 world 坐标系转换到 camera 坐标系。

```python
xyz_camera = points_world_to_camera(xyz_world, world2camera)  # [N, 3]
```

---

### 3. 四元数旋转转换

#### `quat_ego_to_world(rot_ego, ego2global)`
将四元数旋转从 ego 坐标系转换到 world 坐标系。

使用四元数乘法：`rot_world = q(ego->world) ⊗ rot_ego`

```python
rot_world = quat_ego_to_world(rot_ego, ego2global)  # [N, 4]
```

**注意**: 输入和输出格式均为 `[x, y, z, w]`（与 `quaternion_to_rotation_matrix` 一致）。

#### `quat_world_to_ego(rot_world, world2ego)`
将四元数旋转从 world 坐标系转换到 ego 坐标系。

```python
rot_ego = quat_world_to_ego(rot_world, world2ego)  # [N, 4]
```

---

### 4. 相机变换矩阵构建

#### `world2cam_from_e2c(e2c, ego2global)`
从 ego2camera 和 ego2global 构建 world2camera 矩阵。

用于 gsplat 渲染器，它期望 viewmats 是 world->camera。

```python
world2camera = world2cam_from_e2c(e2c=ego2camera, ego2global=ego2global)  # [4, 4]
```

#### `world2ego_from_ego2global(ego2global)`
从 ego2global 计算 world2ego 变换（简单的逆矩阵）。

```python
world2ego = world2ego_from_ego2global(ego2global)  # [4, 4]
```

---

### 5. 相机投影

#### `get_projection_matrix(fx, fy, cx, cy, W, H, znear, zfar)`
从相机内参构建 OpenGL 风格的投影矩阵。

计算将相机坐标系中的点映射到 NDC (Normalized Device Coordinates) 空间 [-1, 1] 的投影矩阵。

```python
P = get_projection_matrix(
    fx=800.0, fy=800.0, cx=320.0, cy=240.0,
    W=640, H=480, znear=0.1, zfar=100.0
)  # [4, 4]
```

**注意**: 返回的是行主序格式（PyTorch 约定）。CUDA 光栅化器通常期望列主序，调用者应在传递给 CUDA 之前转置。

---

### 6. 深度图转换

#### `depth_to_cam_coords(depth_map, intrinsics, eps=1e-8)`
将深度图转换为相机坐标系下的 3D 点。

```python
cam_coords = depth_to_cam_coords(depth_map, intrinsics)  # [H, W, 3] 或 [B, H, W, 3]
```

#### `depth_to_world_coords(depth_map, extrinsics, intrinsics, eps=1e-8)`
将深度图转换为世界坐标系下的 3D 点。

```python
world_coords, cam_coords = depth_to_world_coords(
    depth_map, extrinsics, intrinsics
)  # ([H, W, 3], [H, W, 3]) 或 ([B, H, W, 3], [B, H, W, 3])
```

---

### 7. Plücker 射线

#### `get_plucker_rays(intrinsics, c2w, H, W)`
生成 Plücker 射线嵌入 (Direction + Moment)。

Plücker 坐标是表示 3D 直线的紧凑方式，由方向向量 d 和力矩 m = o × d 组成。

```python
plucker_rays = get_plucker_rays(intrinsics, c2w, H=480, W=640)  # [B, 6, H, W]
```

**输出格式**:
- 前 3 通道: 方向向量 d
- 后 3 通道: 力矩 m = o × d

---

### 8. 其他旋转表示

#### `axis_angle_to_matrix(axis_angle)`
将轴角向量转换为旋转矩阵（使用 Rodrigues 公式）。

```python
rot_matrix = axis_angle_to_matrix(axis_angle)  # [..., 3, 3]
```

#### `matrix_to_rotation_6d(matrix)`
将旋转矩阵转换为 6D 旋转表示（`rotation_6d_to_matrix` 的逆操作）。

```python
rot_6d = matrix_to_rotation_6d(rot_matrix)  # [..., 6]
```

---

## 使用示例

### 示例 1: 将高斯点从 Ego 转换到 World

```python
from GS_Scene.utils.geometry import points_ego_to_world, quat_ego_to_world

# 假设高斯点在 ego 坐标系
xyz_ego = torch.randn(1000, 3)  # [N, 3]
rot_ego = torch.randn(1000, 4)  # [N, 4] [x, y, z, w]
ego2global = torch.eye(4)  # [4, 4]

# 转换到 world 坐标系
xyz_world = points_ego_to_world(xyz_ego, ego2global)
rot_world = quat_ego_to_world(rot_ego, ego2global)
```

### 示例 2: 构建渲染所需的变换矩阵

```python
from GS_Scene.utils.geometry import world2cam_from_e2c

# 从数据集中获取
ego2camera = ...  # [4, 4]
ego2global = ...  # [4, 4]

# 构建 world2camera（gsplat 需要）
world2camera = world2cam_from_e2c(ego2camera, ego2global)
```

### 示例 3: 从深度图生成点云

```python
from GS_Scene.utils.geometry import depth_to_world_coords

depth_map = ...  # [H, W]
extrinsics = ...  # [4, 4] camera2world
intrinsics = ...  # [3, 3]

world_coords, cam_coords = depth_to_world_coords(
    depth_map, extrinsics, intrinsics
)
```

---

## 坐标系转换链

### 完整转换链

```
World (Global)
  ↑ [world2ego = inv(ego2global)]
Ego
  ↑ [ego2camera]
Camera
  ↑ [内参矩阵 K]
Pixel
```

### 常用转换组合

1. **Ego → World → Camera**:
   ```python
   xyz_world = points_ego_to_world(xyz_ego, ego2global)
   xyz_camera = points_world_to_camera(xyz_world, world2camera)
   ```

2. **Camera → World** (用于渲染):
   ```python
   xyz_world = points_camera_to_world(xyz_camera, camera2world)
   ```

3. **构建 World2Camera** (用于 gsplat):
   ```python
   world2camera = world2cam_from_e2c(ego2camera, ego2global)
   ```

---

## 注意事项

1. **四元数格式**: 所有四元数函数使用 `[x, y, z, w]` 格式（与 `quaternion_to_rotation_matrix` 一致）。

2. **矩阵乘法顺序**: `compose_transforms(a, b)` 表示先应用 `b`，再应用 `a`。

3. **批量处理**: 所有函数都支持批量输入（通过 `...` 维度）。

4. **数值稳定性**: 所有函数都包含数值稳定性处理（如 `eps` 参数）。

5. **设备一致性**: 确保输入张量在同一设备上。

---

## 参考实现

- `gs_render/geometry/pose_utils.py`: 矩阵级变换
- `gs_render/geometry/point_transform.py`: 点和四元数变换
- `dggt/utils/geometry.py`: 深度图转换和 Plücker 射线
- `VolSplat/src/geometry/projection.py`: 投影和反投影
