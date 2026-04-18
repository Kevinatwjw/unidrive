import numpy as np
import os
import argparse
import pickle
from tqdm import tqdm
from scipy.ndimage import center_of_mass

def get_drivable_mask(file_path):
    """读取 npz 并提取可行驶区域 (Drivable Area) 的 Mask"""
    try:
        data = np.load(file_path, allow_pickle=True)
        if 'bev_map' in data:
            bev_map = data['bev_map'] 
        elif 'arr_0' in data:
            bev_map = data['arr_0']
        else:
            return None
        
        # 假设第 0 通道是 Drivable Area (根据 save_bevlayout 定义)
        # 形状 (C, H, W) -> 取 (H, W)
        drivable_mask = bev_map[0] 
        return drivable_mask
    except Exception as e:
        return None

def calculate_shift(mask_orig, mask_novel, resolution=0.5):
    """
    计算两个 Mask 重心的物理偏移量 (单位: 米)
    resolution: 0.5m/pixel (根据您的设置)
    """
    # 计算重心 (Center of Mass) - 返回 (y, x)
    # 注意：如果 mask 全空，center_of_mass 会报错或返回 NaN
    if np.sum(mask_orig) == 0 or np.sum(mask_novel) == 0:
        return 0.0, 0.0, 0.0

    cy_orig, cx_orig = center_of_mass(mask_orig)
    cy_novel, cx_novel = center_of_mass(mask_novel)
    
    # 计算像素位移 (Novel - Original)
    # 在 BEV 图中：
    # 假设 H (axis 0) 是前后方向 (X)，W (axis 1) 是左右方向 (Y) 
    # 具体取决于您的 lidar2canvas 定义，通常 W 是横向
    diff_y = (cy_novel - cy_orig) * resolution # 纵向偏移
    diff_x = (cx_novel - cx_orig) * resolution # 横向偏移
    
    # 计算 IoU (Intersection over Union) - 衡量重叠程度
    # IoU 越低，说明地图变动越大
    intersection = np.logical_and(mask_orig, mask_novel).sum()
    union = np.logical_or(mask_orig, mask_novel).sum()
    iou = intersection / union if union > 0 else 0
    
    return diff_x, diff_y, iou

def main():
    parser = argparse.ArgumentParser(description="Quantify BEV Map Changes")
    parser.add_argument("--original_root", type=str, default="./data/bev_layout/12hz_200_200_mini/val")
    parser.add_argument("--novel_root", type=str, required=True)
    parser.add_argument("--imageset", type=str, default="./data/nuscenes_mmdet3d-12Hz/nuscenes_mini_advanced_12Hz_infos_val.pkl")
    parser.add_argument("--scene_index", type=int, default=0, help="分析第几个场景")
    
    args = parser.parse_args()
    
    print(f"Loading metadata...")
    with open(args.imageset, "rb") as f:
        data = pickle.load(f)
        
    scene_tokens = data['scene_tokens'][args.scene_index]
    print(f"Analyzing Scene {args.scene_index} ({len(scene_tokens)} frames)...")
    print(f"{'Frame':<5} | {'Lat Shift(m)':<15} | {'Lon Shift(m)':<15} | {'IoU':<10} | {'Status'}")
    print("-" * 70)
    
    lateral_shifts = []
    
    for i, token in enumerate(scene_tokens):
        orig_path = os.path.join(args.original_root, f"{token}.npz")
        novel_path = os.path.join(args.novel_root, f"{token}.npz")
        
        if not os.path.exists(orig_path) or not os.path.exists(novel_path):
            print(f"{i:<5} | File Missing")
            continue
            
        mask_orig = get_drivable_mask(orig_path)
        mask_novel = get_drivable_mask(novel_path)
        
        # 计算偏移 (diff_x 对应 W 轴，通常是横向; diff_y 对应 H 轴)
        # 注意：这里的 xy 定义取决于 center_of_mass 返回的 (row, col)
        # row -> H -> 纵向(通常), col -> W -> 横向(通常)
        # 但在 BEV 中，经常旋转 90 度，我们需要看数值变化规律来判断
        lat_shift, lon_shift, iou = calculate_shift(mask_orig, mask_novel)
        
        lateral_shifts.append(lat_shift)
        
        # 状态判断
        status = "Changed" if iou < 0.95 else "Same"
        
        # 仅每 5 帧打印一次，避免刷屏，或者打印所有
        # 这里打印所有，您可以看趋势
        print(f"{i:<5} | {lat_shift:>10.2f} m    | {lon_shift:>10.2f} m    | {iou:.4f}     | {status}")

    avg_shift = np.mean(np.abs(lateral_shifts))
    max_shift = np.max(np.abs(lateral_shifts))
    
    print("-" * 70)
    print(f"[Summary]")
    print(f"Average Lateral Map Shift: {avg_shift:.2f} meters")
    print(f"Max Lateral Map Shift:     {max_shift:.2f} meters")
    
    if max_shift > 1.0:
        print("\n✅ DETECTED: Significant map shift detected (Map moved relative to Ego).")
        print("   This confirms the Ego position has changed in the virtual world.")
    else:
        print("\n⚠️ WARNING: Minimal shift detected. Trajectory might not have changed enough.")

if __name__ == "__main__":
    main()