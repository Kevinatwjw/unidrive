import pickle
import os
from tqdm import tqdm

# 路径配置
pickle_path = "./data/annos/video_pickle_data.pkl"
data_root = "./data/nuscenes/"

def find_valid_indices():
    print(f"正在加载 {pickle_path} ...")
    with open(pickle_path, "rb") as f:
        anno_data = pickle.load(f)
        anno_file = anno_data["anno_file"] # 这是一个列表，包含所有样本序列

    valid_indices = []
    print(f"总样本数: {len(anno_file)}")
    print("正在扫描本地存在的 Mini 数据集样本...")

    # 遍历所有样本
    for index, sample in enumerate(tqdm(anno_file)):
        # 获取该样本第0帧、CAM_FRONT相机的相对路径
        # 结构通常是: samples/CAM_FRONT/xxx.jpg
        rel_path = sample["frames"]["CAM_FRONT"][0]
        
        # 拼接完整路径
        full_path = os.path.join(data_root, rel_path)
        
        # 检查文件是否存在
        if os.path.exists(full_path):
            valid_indices.append(index)
            # 找到前 5 个就够用了，不需要全部找完
            if len(valid_indices) >= 500:
                break

    print("-" * 30)
    if len(valid_indices) > 0:
        print(f"找到 Mini 数据集的有效索引 (Sample Index): {valid_indices}")
        print(f"请在 inference_video.py 中将 sample_index 设置为: {valid_indices[0]}")
    else:
        print("未找到任何有效文件。请检查 data_root 路径是否正确，或者你的 mini 数据集是否解压到了 ./data/nuscenes/")

if __name__ == "__main__":
    find_valid_indices()