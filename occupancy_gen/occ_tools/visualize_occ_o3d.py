import argparse
import os
import sys
from typing import Tuple, Union

import numpy as np
import open3d as o3d

# NuScenes Occupancy 标准颜色表 (0-16 类)
# 17 为 free (不显示)
PALETTE = np.array([
    [0, 0, 0, 255],                # 0: noise/undefined
    [255, 158, 0, 255],            # 1: barrier (orange)
    [0, 0, 230, 255],              # 2: bicycle (blue)
    [47, 79, 79, 255],             # 3: bus (dark slate grey)
    [220, 20, 60, 255],            # 4: car (crimson)
    [255, 69, 0, 255],             # 5: construction_vehicle (orange red)
    [255, 140, 0, 255],            # 6: motorcycle (dark orange)
    [233, 150, 70, 255],           # 7: pedestrian (dark salmon)
    [255, 61, 99, 255],            # 8: traffic_cone (red)
    [112, 128, 144, 255],          # 9: trailer (slate grey)
    [222, 184, 135, 255],          # 10: truck (burlywood)
    [0, 175, 0, 255],              # 11: driveable_surface -> map to vegetation color? No, standard is different
    # 这里修正为常用路面颜色，或者保持 NuScenes Occ 官方定义
    [165, 42, 42, 255],            # 11: driveable_surface (brownish) - actually nuscenes occ maps differs slightly
    [0, 207, 191, 255],            # 12: other_flat
    [75, 0, 75, 255],              # 13: sidewalk
    [255, 0, 0, 255],              # 14: terrain
    [128, 128, 128, 255],          # 15: manmade
    [0, 175, 0, 255],              # 16: vegetation (Green)
    [255, 255, 255, 255]           # 17: free
], dtype=np.float32)

# 为了视觉效果更好，归一化到 0-1
PALETTE_RGB = PALETTE[:, :3] / 255.0

VOXEL_SIZE = np.array([0.4, 0.4, 0.4], dtype=np.float32)
EMPTY_LABEL_ID = 17


def _get_points_from_npz(data: np.lib.npyio.NpzFile) -> Tuple[np.ndarray, np.ndarray]:
    """
    智能解析 npz 文件，返回 (points, labels).
    优先使用 'points_world' (稀疏点云), 其次使用 'semantics' (稠密体素).
    """
    keys = data.files
    
    # ---------------------------------------------------------
    # 情况 A: 已经是世界坐标系的点云 (我们生成的 static_scene0.npz)
    # ---------------------------------------------------------
    # if 'points_world' in keys and 'labels' in keys:
    #     print("[Loader] 检测到稀疏点云格式 (points_world).")
    #     points = data['points_world']
    #     labels = data['labels']
    #     return points, labels

    # ---------------------------------------------------------
    # 情况 B: 稠密体素网格 (原始 GT labels.npz)
    # ---------------------------------------------------------
    if 'semantics' in keys or 'occ' in keys:
        print("[Loader] 检测到稠密体素格式 (semantics grid).")
        semantics = data['semantics'] if 'semantics' in keys else data['occ']
        
        # 确定原点
        if 'origin_world' in keys:
            # 如果包含世界原点信息 (例如 build 生成的中间产物)
            origin = data['origin_world']
        else:
            # 默认为单帧 GT 的局部坐标原点 (NuScenes 默认)
            print("[Loader] 未找到 origin_world，使用默认 NuScenes 局部原点 [-40, -40, -1].")
            origin = np.array([-40.0, -40.0, -1.0])

        # 解析体素索引
        # 注意: NuScenes Occ 数据形状通常为 (X, Y, Z) = (200, 200, 16)
        # np.nonzero 返回的顺序是 (dim0_idx, dim1_idx, dim2_idx)
        # 所以 ix, iy, iz 对应 shape 的 (X, Y, Z)
        ix, iy, iz = np.nonzero(semantics != EMPTY_LABEL_ID)
        
        if len(ix) == 0:
            return np.zeros((0, 3)), np.zeros((0,))

        labels = semantics[ix, iy, iz]

        # 转换为物理坐标
        # P = Origin + (Index + 0.5) * VoxelSize
        x = origin[0] + (ix + 0.5) * VOXEL_SIZE[0]
        y = origin[1] + (iy + 0.5) * VOXEL_SIZE[1]
        z = origin[2] + (iz + 0.5) * VOXEL_SIZE[2]

        points = np.stack([x, y, z], axis=-1)
        return points, labels

    else:
        raise ValueError(f"无法识别的文件格式，包含的键: {keys}")


def main():
    parser = argparse.ArgumentParser(description="Open3D Visualize Occupancy")
    parser.add_argument("--occ-path", type=str, required=True, help="Path to .npz file")
    parser.add_argument("--voxel-size", type=float, default=0.4, help="Voxel size for rendering point size")
    parser.add_argument("--downsample", type=int, default=1, help="Downsample factor (e.g. 2 means skip every 2nd point)")
    parser.add_argument("--bg-black", action="store_true", help="Use black background")
    args = parser.parse_args()

    if not os.path.exists(args.occ_path):
        print(f"Error: File not found {args.occ_path}")
        return

    # 1. 加载数据
    print(f"Loading {args.occ_path}...")
    try:
        data = np.load(args.occ_path)
        points, labels = _get_points_from_npz(data)
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    print(f"Loaded {points.shape[0]} points.")
    if points.shape[0] == 0:
        print("Warning: Point cloud is empty.")
        return

    # 2. 下采样 (可选，用于快速预览大场景)
    if args.downsample > 1:
        points = points[::args.downsample]
        labels = labels[::args.downsample]
        print(f"Downsampled to {points.shape[0]} points.")

    # 3. 颜色映射
    # 确保 label 在 palette 范围内
    max_label = PALETTE_RGB.shape[0] - 1
    labels = np.clip(labels, 0, max_label).astype(int)
    colors = PALETTE_RGB[labels]

    # 4. 创建 Open3D 对象
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)

    # 5. 设置可视化窗口
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="Occupancy Viewer", width=1280, height=720)
    
    # 添加点云
    vis.add_geometry(pcd)
    
    # 添加坐标轴 (原点) - 尺寸设为 2 米
    # 如果是世界坐标，这个原点可能在很远的地方；如果是局部坐标，它在车底
    axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=2.0, origin=[0, 0, 0])
    vis.add_geometry(axis)

    # 渲染选项
    opt = vis.get_render_option()
    if args.bg_black:
        opt.background_color = np.asarray([0, 0, 0])
    else:
        opt.background_color = np.asarray([1, 1, 1]) # 白色背景
    
    # 设置点的大小
    opt.point_size = 3.0 

    # 自动调整视角以包含所有点
    vis.poll_events()
    vis.update_renderer()
    
    print("\n[Controls]")
    print("  Left Mouse + Drag  : Rotate")
    print("  Ctrl + Left + Drag : Pan")
    print("  Scroll Wheel       : Zoom")
    print("  +/-                : Increase/Decrease Point Size")
    print("  Q                  : Quit")
    
    vis.run()
    vis.destroy_window()

if __name__ == "__main__":
    main()