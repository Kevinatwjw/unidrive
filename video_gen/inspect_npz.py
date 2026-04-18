import os
import numpy as np
import glob

def analyze_all_depth_npz(root_path):
    # 递归搜索所有 depth_data.npz
    npz_pattern = os.path.join(root_path, "**/depth_data.npz")
    npz_files = glob.glob(npz_pattern, recursive=True)
    
    if not npz_files:
        print(f"在路径 {root_path} 下未找到任何 depth_data.npz")
        return

    print(f"共发现 {len(npz_files)} 个深度文件。正在统计数值范围...\n")
    
    global_stats = {"min": float('inf'), "max": float('-inf'), "types": set()}

    for file_path in npz_files:
        try:
            with np.load(file_path) as data:
                # 每个 npz 包含 6 个视角 (arr_0 ~ arr_5)
                for key in data.files:
                    arr = data[key]
                    d_min, d_max = np.min(arr), np.max(arr)
                    global_stats["min"] = min(global_stats["min"], d_min)
                    global_stats["max"] = max(global_stats["max"], d_max)
                    global_stats["types"].add(str(arr.dtype))
        except Exception as e:
            print(f"读取失败 {file_path}: {e}")

    print("="*40)
    print(f"【统计报告】")
    print(f"扫描文件数: {len(npz_files)}")
    print(f"数据类型: {list(global_stats['types'])}")
    print(f"全局最小值: {global_stats['min']:.4f}")
    print(f"全局最大值: {global_stats['max']:.4f}")
    
    # 逻辑推断
    if global_stats['min'] < 0:
        print("\n[警告] 发现负值深度！这会导致 Warping 计算出现 NaN。")
    elif global_stats['max'] > 50:
        print("\n[结论] 数据极有可能是物理深度（米），范围约为 0-80m。")
        print("建议 load_img 处理逻辑: image = image / 100.0 (缩放至 0-1 供模型使用)")
    elif global_stats['max'] <= 1.05:
        print("\n[结论] 数据已是归一化深度 [0, 1]。")
        print("建议 load_img 处理逻辑: image = image + 1e-4 (仅加微小偏置防止除零)")
    print("="*40)

if __name__ == "__main__":
    analyze_all_depth_npz("data/results/video/render_maps/val/")