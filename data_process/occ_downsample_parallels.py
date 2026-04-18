import numpy as np
from scipy.ndimage import zoom
import yaml
from numba import njit
import os
from tqdm import tqdm
import argparse
from pathlib import Path
import numba as nb
import copy
import pickle
from multiprocessing import Pool, cpu_count
import functools

# -------------------- 核心处理函数 --------------------
@njit
def get_max_occurrence_label(block):
    counts = np.bincount(block)
    if len(counts) < 2:
        return 0
    return np.argmax(counts[1:]) + 1

@njit
def resample(labels, quantize_size):
    original_shape = labels.shape
    result = np.zeros(quantize_size, dtype=labels.dtype)
    
    z_step = original_shape[0] // quantize_size[0]
    y_step = original_shape[1] // quantize_size[1]
    x_step = original_shape[2] // quantize_size[2]
    
    for i in range(quantize_size[0]):
        for j in range(quantize_size[1]):
            for k in range(quantize_size[2]):
                z_start = i * z_step
                z_end = (i+1) * z_step
                y_start = j * y_step
                y_end = (j+1) * y_step
                x_start = k * x_step
                x_end = (k+1) * x_step
                
                block = labels[z_start:z_end, y_start:y_end, x_start:x_end]
                result[i,j,k] = get_max_occurrence_label(block.flatten())
    return result

# -------------------- 数据加载与转换 --------------------

@nb.jit('u1[:,:,:](u1[:,:,:],i8[:,:])', nopython=True, cache=True)
def nb_process_label(processed_label, sorted_pairs):
    current_index = sorted_pairs[0, :3]
    counter = np.zeros(256, dtype=np.uint16)
    for row in sorted_pairs:
        if not np.array_equal(row[:3], current_index):
            processed_label[current_index[0], current_index[1], current_index[2]] = np.argmax(counter)
            counter.fill(0)
            current_index = row[:3]
        counter[row[3]] += 1
    processed_label[current_index[0], current_index[1], current_index[2]] = np.argmax(counter)
    return processed_label

def load_occ_gt(occ_path, grid_size=(800, 800, 64), voxel_size=(0.125, 0.125, 0.125)):
    """
    加载 generate_occ.py 生成的稀疏数据，并转换为稠密矩阵用于降采样计算。
    """
    try:
        with open(occ_path, 'rb') as f:
            data = pickle.load(f)
        
        coords = data[:, :3].astype(np.int64)
        labels = data[:, 3].astype(np.uint8)

        # 【核心逻辑】：输入数据的标签 0 代表 Noise，是有效物体。
        # 为了在稠密矩阵中区分“空气(Empty)”和“噪声(Noise)”，必须 +1。
        # 此时：0=Empty, 1=Noise, 2=Animal ...
        labels += 1 

        valid_mask = (coords[:, 0] >= 0) & (coords[:, 0] < grid_size[0]) & \
                     (coords[:, 1] >= 0) & (coords[:, 1] < grid_size[1]) & \
                     (coords[:, 2] >= 0) & (coords[:, 2] < grid_size[2])
        
        coords = coords[valid_mask]
        labels = labels[valid_mask]

        if len(coords) == 0:
            return np.zeros(grid_size, dtype=np.uint8)

        sorted_indices = np.lexsort((coords[:, 2], coords[:, 1], coords[:, 0]))
        sorted_data = np.hstack((
            coords[sorted_indices], 
            labels[sorted_indices].reshape(-1, 1).astype(np.int64)
        ))

        label_matrix = np.zeros(grid_size, dtype=np.uint8)
        return nb_process_label(label_matrix, sorted_data)

    except Exception as e:
        print(f"[Error] Failed to load {occ_path}: {e}")
        return np.zeros(grid_size, dtype=np.uint8)

def save_as_sparse_pickle(dense_grid, save_path):
    """
    将稠密矩阵还原为稀疏的 (N, 4) 格式并保存为 pickle (npy)。
    """
    try:
        # 1. 提取非空体素的坐标 (x, y, z)
        # dense_grid 中，0 代表 Empty，>0 代表有效物体
        x, y, z = np.nonzero(dense_grid)
        
        if len(x) == 0:
            # 如果全是空的，保存空数组
            sparse_data = np.zeros((0, 4), dtype=np.int32)
        else:
            # 2. 提取对应的标签
            labels = dense_grid[x, y, z]
            
            # 【核心逻辑】：标签还原
            # 我们之前加载时执行了 labels += 1 (0变成1, 1变成2...)
            # 现在保存时必须减回去，恢复原始语义 (1变成0, 2变成1...)
            # 这样输出文件里的 0 再次代表 Noise，符合 nuscenes.yaml 定义
            labels = labels.astype(np.int32) - 1
            
            # 3. 堆叠为 (N, 4) 数组: [x, y, z, label]
            sparse_data = np.stack([x, y, z, labels], axis=1).astype(np.int32)
        
        # 4. 保存为 pickle
        with open(save_path, 'wb') as f:
            pickle.dump(sparse_data, f)
            
    except Exception as e:
        print(f"[Error] Failed to save {save_path}: {e}")

# -------------------- 并行处理框架 --------------------
def generate_save_path(input_path, save_base, quant_size):
    """生成输出文件路径，强制后缀为 .npy"""
    parent_dir = os.path.basename(os.path.dirname(input_path))
    file_name = os.path.basename(input_path)
    
    # 强制保持 .npy 后缀
    if not file_name.endswith('.npy'):
        file_name = os.path.splitext(file_name)[0] + '.npy'
    
    return os.path.join(
        save_base,
        f"dense_voxels_with_semantic",
        parent_dir,
        file_name
    )

class QuantizationProcessor:
    def __init__(self, config_path, pkl_path, data_dir, output_dir, target_size, origin_size, voxel_size, method, workers):
        with open(config_path) as f:
            config = yaml.safe_load(f)
        self.label_map = np.array(list(config['learning_map'].values()), dtype=np.uint8)
        
        self.file_list = self._discover_files(pkl_path=pkl_path, data_dir=data_dir)
        self.target_size = tuple(target_size)
        self.origin_size = tuple(origin_size)
        self.voxel_size = tuple(voxel_size)
        self.output_dir = output_dir
        self.method = method
        self.workers = workers if workers > 0 else cpu_count()
        
        self._filter_processed_files()
        
    def _discover_files(self, pkl_path, data_dir):
        print(f"读取 PKL: {pkl_path}")
        with open(pkl_path, 'rb') as f:
            infos = pickle.load(f)['infos']
        
        valid_files = []
        processed_dirs = set()

        print(f"正在扫描输入目录: {data_dir} ...")
        
        for info in tqdm(infos, desc="Scanning Files"):
            sample_token = info['token']
            if sample_token in processed_dirs:
                continue
            processed_dirs.add(sample_token)

            sample_dir = os.path.join(data_dir, sample_token)
            if not os.path.exists(sample_dir):
                continue
            
            try:
                files = os.listdir(sample_dir)
                for file in files:
                    if file.endswith('.npy'):
                        full_path = os.path.join(sample_dir, file)
                        valid_files.append(full_path)
                        break 
            except OSError:
                continue

        print(f"扫描完成: 在 {len(infos)} 个样本信息中找到 {len(valid_files)} 个有效数据文件。")
        return valid_files
    
    def _filter_processed_files(self):
        valid_files = []
        for fpath in self.file_list:
            save_path = generate_save_path(fpath, self.output_dir, self.target_size)
            if not os.path.exists(save_path):
                valid_files.append(fpath)
        print(f"原始文件数: {len(self.file_list)} | 待处理: {len(valid_files)}")
        self.file_list = valid_files
    
    def _process_single(self, file_path):
        save_path = generate_save_path(file_path, self.output_dir, self.target_size)
        if os.path.exists(save_path):
            return "skipped"
        
        try:
            # 1. 加载并稀疏转稠密 (Label +1)
            orig_labels = load_occ_gt(file_path, grid_size=self.origin_size, voxel_size=self.voxel_size)
            mapped_labels = orig_labels 
            
            # 2. 稠密矩阵降采样
            if self.method == 'max':
                resampled = resample(mapped_labels, self.target_size)
            elif self.method == 'nearest':
                scales = np.array(self.target_size) / np.array(orig_labels.shape)
                resampled = zoom(mapped_labels, scales, order=0)
            else:
                raise ValueError(f"未知方法: {self.method}")
            
            # 3. 稠密转稀疏保存 (Label -1, Save as Pickle)
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            save_as_sparse_pickle(resampled, save_path)
            
            return "success"
        except Exception as e:
            print(f"处理失败 {file_path}: {str(e)}")
            return "failed"
    
    def run(self):
        if not self.file_list:
            print("没有需要处理的文件")
            return
        
        processor = functools.partial(self._process_single)
        
        with Pool(processes=self.workers) as pool:
            results = []
            with tqdm(total=len(self.file_list), desc="处理进度") as pbar:
                for status in pool.imap_unordered(processor, self.file_list):
                    results.append(status)
                    pbar.update()
        
        stats = {
            'total': len(results),
            'success': results.count('success'),
            'skipped': results.count('skipped'),
            'failed': results.count('failed')
        }
        print(f"处理完成 | 成功: {stats['success']} 跳过: {stats['skipped']} 失败: {stats['failed']}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="3D体素数据量化处理器")
    parser.add_argument('--config_path', type=str, default='gs_render/data_process/nuplan.yaml')
    parser.add_argument('--pkl_path', type=str, default='data/nuplan_pkls/mini/nuplan_mini_10hz_val.pkl')
    parser.add_argument('--data_base_path', type=str, default='data/GT_occ_fast_val/dense_voxels_with_semantic')
    parser.add_argument('--save_base_path', type=str, default='data/GT_occ_fast_val_400')
    parser.add_argument('--quantize_size', type=int, nargs=3, default=[400, 400, 32])
    parser.add_argument('--method', choices=['max', 'nearest'], default='max')
    parser.add_argument('--workers', type=int, default=64)
    parser.add_argument('--origin_size', type=int, nargs=3, default=[800, 800, 64])
    parser.add_argument('--voxel_size', type=float, nargs=3, default=[0.125, 0.125, 0.125])
    
    args = parser.parse_args()
    
    processor = QuantizationProcessor(
        config_path=args.config_path,
        pkl_path=args.pkl_path,
        data_dir=args.data_base_path,
        output_dir=args.save_base_path,
        target_size=args.quantize_size,
        origin_size=args.origin_size,
        voxel_size=args.voxel_size,
        method=args.method,
        workers=args.workers
    )
    processor.run()

"""
python ./data_process/occ_downsample_parallels.py \
  --config_path ./data_process/config-800.yaml \
  --pkl_path ./data/nuscenes_mmdet3d-12Hz/nuscenes_mini_advanced_12Hz_infos_val.pkl \
  --data_base_path ./data/GT_occupancy_mini_12Hz_800_800/dense_voxels_with_semantic \
  --save_base_path ./data/GT_occupancy_mini_12Hz_200 \
  --origin_size 800 800 64 \
  --quantize_size 200 200 16 \
  --voxel_size 0.125 0.125 0.125 \
  --method max \
  --workers 16
"""