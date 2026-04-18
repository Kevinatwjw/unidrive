import argparse
import os
import imageio
import numpy as np
import torch
import pickle  # 新增：用于读取 pkl 获取场景信息
from torch.utils.data import DataLoader
from tqdm import tqdm

# 引入项目中的工具模块
from dataload_util import CustomDataset_Tframe_12hz
from visualize_nuscenes_occupancy import draw_nusc_occupancy_Bev_Front

def load_token_metadata(pkl_path):
    """
    加载 pkl 文件并构建 token -> {scene_token} 的映射
    [修改版]：强制使用 pkl 中的场景顺序索引 (0, 1, 2...) 来命名场景
    """
    print(f"Loading metadata from {pkl_path}...")
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
    
    meta_map = {}
    
    # 策略 A: 如果 pkl 中有 'scene_tokens' 列表 (UniScene/MMDet3D 格式通常都有)
    # 这是最稳的方法，直接对应 pkl 里的第 0 个场景、第 1 个场景...
    if 'scene_tokens' in data:
        print(f"-> Found 'scene_tokens' list. Mapping {len(data['scene_tokens'])} scenes by index.")
        
        for idx, tokens in enumerate(data['scene_tokens']):
            # 强制命名为 scene_0000, scene_0001, ...
            scene_name = f"scene_{idx:04d}"
            
            for token in tokens:
                meta_map[token] = {
                    'scene': scene_name
                }

    # 策略 B: 如果没有 'scene_tokens'，则遍历 infos 并动态通过 token 变化来分配 ID
    else:
        print("-> 'scene_tokens' list not found. Falling back to linear scan.")
        infos = data['infos'] if 'infos' in data else data
        
        current_scene_idx = -1
        last_scene_token = None
        
        for info in infos:
            token = info['token']
            # 获取原始的 scene_token 用来判断场景是否切换
            raw_scene_token = info.get('scene_token') or info.get('scene_name')
            
            # 如果原始 token 变了，说明切场景了，索引+1
            if raw_scene_token != last_scene_token:
                current_scene_idx += 1
                last_scene_token = raw_scene_token
            
            scene_name = f"scene_{current_scene_idx:04d}"
            
            meta_map[token] = {
                'scene': scene_name
            }
            
    return meta_map


def render_frame(token, gen_result_path, bev_layout, save_path):
    """
    单个帧的渲染逻辑提取，供两种模式复用
    """
    # 2. 读取生成的 Occupancy (.npz)
    npz_file = os.path.join(gen_result_path, f"{token}.npz")
    
    # [修复1]：显式报错。如果找不到文件，打印出来，不再静默失败
    if not os.path.exists(npz_file):
        print(f"\n[ERROR] File missing: {npz_file}") 
        # 这里不return None了，或者你可以选择在这里直接抛出异常，为了流程继续我们打印后返回None
        return None

    try:
        pred_i = np.load(npz_file)['occ'] 
    except Exception as e:
        print(f"[Error] Failed to load {npz_file}: {e}")
        return None

    # 4. 路径设置
    save_folder = os.path.join(save_path, "{}_assets".format(token))
    cat_save_file = os.path.join(save_path, "{}_cat_vis.png".format(token))

    # 5. 调用核心可视化函数
    cat_image = draw_nusc_occupancy_Bev_Front(
        voxels=pred_i, 
        vox_origin=np.array([-50, -50, -5]), 
        voxel_size=np.array([0.5, 0.5, 0.5]), 
        grid=np.array([200, 200, 16]),
        pred_lidarseg=None,
        target_lidarseg=None,
        save_folder=save_folder,
        cat_save_file=cat_save_file,
        cam_positions=None,
        focal_positions=None,
        bev_layout=bev_layout, 
    )
    return cat_image

def save_video(images, output_path, fps=6):
    """
    保存视频的通用函数
    """
    if len(images) > 0:
        try:
            print(f" -> Saving video to: {output_path} ({len(images)} frames)")
            with imageio.get_writer(output_path, fps=fps) as video:
                for image in images:
                    image = np.array(image)
                    video.append_data(image)
        except Exception as e:
            print(f"[Error] Saving video failed: {e}")
    else:
        print(f"[Warning] No images to save for {output_path}")

def main(args):
    print("Initializing Visualization Pipeline...")
    
    Tframe = 5
    bev_ch_use = [0, 2, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]
    vis_root = args.vis_output_dir
    os.makedirs(vis_root, exist_ok=True)

    # 如果是 Scene 模式，必须先加载 metadata 建立 Token 到 Scene 的映射
    token_meta_map = {}
    if args.vis_mode == 'scene':
        token_meta_map = load_token_metadata(args.imageset)

    # Dataset 初始化
    dataset = CustomDataset_Tframe_12hz(
        args.imageset, 
        args.occ_base_path, 
        args.bev_path, 
        bev_ch_use, 
        meta_num=4, 
        Tframe=Tframe, 
        use_clip=True, 
        return_token=True
    )

    loader = DataLoader(
        dataset, batch_size=1, shuffle=False, num_workers=0, pin_memory=False, drop_last=False
    )

    print(f"Start processing {len(loader)} batches in [{args.vis_mode.upper()}] mode...")

    # ==========================================
    # 模式 A: 按 Clip (Batch) 生成 (原始逻辑)
    # ==========================================
    if args.vis_mode == 'clip':
        for i_iter_val, batch_data in enumerate(tqdm(loader)):
            tokens = batch_data[4]
            bev_ori = batch_data[5]

            save_path = os.path.join(vis_root, str(i_iter_val))
            video_filepath = os.path.join(save_path, "output.mp4")
            
            if os.path.exists(video_filepath) and not args.overwrite:
                continue
            
            os.makedirs(save_path, exist_ok=True)
            images = []
            
            for i_t in range(Tframe):
                token = tokens[i_t][0]
                bev_layout = bev_ori[0][i_t].cpu().numpy()
                
                img = render_frame(token, args.gen_result_path, bev_layout, save_path)
                if img is not None:
                    images.append(img)
            
            save_video(images, video_filepath, fps=2)

    # 模式 B: 按 Scene (场景) 生成 [重构版]
    # ==========================================
    elif args.vis_mode == 'scene':
        # 初始化状态变量
        current_scene_id = None
        current_scene_images = []  # 相当于 clip 模式里的 images 列表，只是这个列表会很大
        
        # 简单的去重标记，防止 DataLoader 滑动窗口导致的重复帧
        # 比如 Batch1 是 [0,1,2,3,4], Batch2 是 [1,2,3,4,5]，不加这个逻辑视频会鬼畜
        processed_tokens_in_current_scene = set() 

        for i_iter_val, batch_data in enumerate(tqdm(loader)):
            tokens = batch_data[4]      # [1, T]
            bev_ori = batch_data[5]     # [1, T, C, H, W]

            # 遍历 Batch 里的每一帧
            for i_t in range(Tframe):
                token = tokens[i_t][0]
                
                # 1. 获取当前帧的场景 ID
                if token not in token_meta_map:
                    continue
                scene_id = token_meta_map[token]['scene']

                # 2. 检测场景是否切换
                # 如果当前有正在处理的场景，且新进来的帧属于下一个场景 -> 结算上一单
                if current_scene_id is not None and scene_id != current_scene_id:
                    # 场景结束，保存视频
                    scene_save_path = os.path.join(vis_root, current_scene_id)
                    video_filepath = os.path.join(scene_save_path, f"{current_scene_id}.mp4")
                    
                    if not os.path.exists(video_filepath) or args.overwrite:
                        save_video(current_scene_images, video_filepath, fps=6)
                    
                    # 清空列表，准备迎接新场景
                    current_scene_images = []
                    processed_tokens_in_current_scene = set()

                # 更新当前场景 ID
                current_scene_id = scene_id
                
                # 建立当前场景的文件夹（如果还没有）
                scene_save_path = os.path.join(vis_root, current_scene_id)
                os.makedirs(scene_save_path, exist_ok=True)

                # 3. 渲染并添加到列表
                # [关键] 必须检查是否已经处理过这个 Token，否则 12Hz 的滑动窗口会导致每帧重复 5 次
                if token not in processed_tokens_in_current_scene:
                    bev_layout = bev_ori[0][i_t].cpu().numpy()
                    
                    # 渲染
                    img = render_frame(token, args.gen_result_path, bev_layout, scene_save_path)
                    
                    if img is not None:
                        current_scene_images.append(img)
                        processed_tokens_in_current_scene.add(token)

        # 4. 循环结束，把最后遗留的一个场景保存了
        if len(current_scene_images) > 0 and current_scene_id:
            scene_save_path = os.path.join(vis_root, current_scene_id)
            video_filepath = os.path.join(scene_save_path, f"{current_scene_id}.mp4")
            if not os.path.exists(video_filepath) or args.overwrite:
                save_video(current_scene_images, video_filepath, fps=6)

    print("Visualization processing complete.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Standalone Visualization for OccDiT Results")
    
    parser.add_argument("--imageset", type=str, 
                        default="./data/nuscenes_mmdet3d-12Hz/nuscenes_mini_advanced_12Hz_infos_train.pkl",
                        help="Path to dataset infos pkl")
    parser.add_argument("--occ_base_path", type=str, 
                        default="./data/GT_occupancy_mini_12Hz_800_800/dense_voxels_with_semantic/",
                        help="Path to Ground Truth Occupancy")
    parser.add_argument("--bev_path", type=str, 
                        default="./data/bev_layout/12hz_200_200_mini/train",
                        help="Path to BEV Layouts")
    parser.add_argument("--gen_result_path", type=str, required=True,
                        help="Path where the .npz files were saved")
    parser.add_argument("--vis_output_dir", type=str, default="./vis_results_standalone",
                        help="Root directory to save visualizations")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing videos")
    
    # 新增参数
    parser.add_argument("--vis_mode", type=str, default="clip", choices=["clip", "scene"],
                        help="Visualization mode: 'clip' for batch-wise (short) videos, 'scene' for full continuous scene videos")

    args = parser.parse_args()
    main(args)


"""
python occupancy_gen/12hz_processing/visualize_occupancy.py \
    --imageset "./data/nuscenes_mmdet3d-12Hz/nuscenes_mini_advanced_12Hz_infos_val.pkl" \
    --occ_base_path "./data/GT_occupancy_mini_12Hz_800_800/dense_voxels_with_semantic/" \
    --bev_path "./data/bev_layout/12hz_200_200_mini/val" \
    --gen_result_path "./data/results/occupancy/eval_results_mini_800_800_12Hz/val" \
    --vis_output_dir "./data/results/occupancy/video12hz_scene/val" \
    --vis_mode scene \
    --overwrite

python occupancy_gen/12hz_processing/visualize_occupancy.py \
    --imageset "./data/nuscenes_mmdet3d-12Hz/nuscenes_mini_advanced_12Hz_infos_val.pkl" \
    --occ_base_path "./data/GT_occupancy_mini_12Hz_800_800/dense_voxels_with_semantic/" \
    --bev_path "./data/bev_layout/12hz_200_200_mini/val" \
    --gen_result_path "./data/results/occupancy/eval_results_mini_800_800_12Hz/val" \
    --vis_output_dir "./data/results/occupancy/video12hz_clip/val" \
    --vis_mode clip \
    --overwrite
"""