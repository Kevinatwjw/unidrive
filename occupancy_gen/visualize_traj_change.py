import numpy as np
import os
import argparse
import pickle
import cv2
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm
from pyquaternion import Quaternion

# 引入您提供的 map_visualizer 中的可视化函数
from map_visualizer import visualize_map 

def render_bev_image(file_path, title=None):
    """读取 npz 并转换为带有标题的图片数组"""
    try:
        data = np.load(file_path, allow_pickle=True)
        if 'bev_map' in data:
            bev_map = data['bev_map'] 
        elif 'arr_0' in data:
            bev_map = data['arr_0']
        else:
            return None

        # 1. 转换为 RGB 图像 (H, W, 3)
        img_np = visualize_map(bev_map, target_size=800)
        
        # 2. 添加标题文字
        if title:
            img_pil = Image.fromarray(img_np)
            draw = ImageDraw.Draw(img_pil)
            # 尝试加载默认字体
            try:
                # 字体大小根据图片大小自适应 (800x800 图片用 40号字)
                font_size = 40
                font = ImageFont.truetype("DejaVuSans-Bold.ttf", font_size)
            except:
                font = None # 使用默认位图字体
            
            # 在左上角绘制文字 (黑色描边+白色填充，确保清晰)
            text_pos = (20, 20)
            text_color = (255, 255, 255)
            outline_color = (0, 0, 0)
            
            # 描边逻辑
            x, y = text_pos
            draw.text((x-1, y), title, font=font, fill=outline_color)
            draw.text((x+1, y), title, font=font, fill=outline_color)
            draw.text((x, y-1), title, font=font, fill=outline_color)
            draw.text((x, y+1), title, font=font, fill=outline_color)
            
            # 正文
            draw.text(text_pos, title, font=font, fill=text_color)
            
            img_np = np.array(img_pil)

        return img_np
    except Exception as e:
        print(f"[Error] reading {file_path}: {e}")
        return None

def process_single_frame(args):
    """处理单帧模式 (简单保存图片)"""
    print(f"--- Mode: Single Frame Check ---")
    print(f"Token: {args.token}")
    
    # 1. 原始图
    orig_path = os.path.join(args.original_root, f"{args.token}.npz")
    save_path_orig = os.path.join(args.save_dir, f"vis_original_{args.token}.png")
    img_orig = render_bev_image(orig_path)
    if img_orig is not None:
        Image.fromarray(img_orig).save(save_path_orig)
        print(f"Saved: {save_path_orig}")
    
    # 2. 新图
    novel_path = os.path.join(args.novel_root, f"{args.token}.npz")
    save_path_novel = os.path.join(args.save_dir, f"vis_novel_{args.token}.png")
    img_novel = render_bev_image(novel_path)
    if img_novel is not None:
        Image.fromarray(img_novel).save(save_path_novel)
        print(f"Saved: {save_path_novel}")

def process_scene_video(args):
    """处理全场景视频模式 (支持布局控制和分割线)"""
    print(f"--- Mode: Scene Video Generation ---")
    print(f"Loading metadata from {args.imageset}...")
    
    with open(args.imageset, "rb") as f:
        data = pickle.load(f)
    
    # 1. 确定场景的所有 Token
    scene_tokens = []
    target_scene_token_id = args.scene_token
    
    # 逻辑：优先用 Token，没有则用 Index
    if target_scene_token_id is None and args.scene_index is not None:
        if args.scene_index < len(data['scene_tokens']):
            scene_tokens = data['scene_tokens'][args.scene_index]
            first_info = [x for x in data['infos'] if x['token'] == scene_tokens[0]][0]
            target_scene_token_id = first_info.get('scene_token', f'Scene_{args.scene_index}')
            print(f"Selected Scene Index {args.scene_index} -> {len(scene_tokens)} frames")
        else:
            print(f"Error: Scene index {args.scene_index} out of range.")
            return
    elif target_scene_token_id is not None:
        # 遍历查找 Scene Token
        found = False
        for s_tokens in data['scene_tokens']:
            if not s_tokens: continue
            first_frame_token = s_tokens[0]
            # 这里为了快一点，假设 infos 是按顺序的或者建立索引，这里简单遍历
            # 注意：实际大规模数据这样查很慢，建议用 scene_index
            info = next((x for x in data['infos'] if x['token'] == first_frame_token), None)
            if info and info.get('scene_token') == target_scene_token_id:
                scene_tokens = s_tokens
                found = True
                break
        if not found:
            print(f"Error: Scene Token {target_scene_token_id} not found.")
            return
    else:
        print("Error: Please provide either --scene_index or --scene_token")
        return

    # 2. 准备视频写入
    layout_mode = args.layout # 'horizontal' or 'vertical'
    video_path = os.path.join(args.save_dir, f"video_{target_scene_token_id}_{layout_mode}.mp4")
    fps = 4 
    
    # 预读第一帧确定尺寸
    sample_img = render_bev_image(os.path.join(args.original_root, f"{scene_tokens[0]}.npz"))
    if sample_img is None:
        print("Error: Could not read first frame.")
        return
        
    h, w, _ = sample_img.shape
    
    # --- [关键逻辑] 计算拼接后的尺寸 ---
    line_thickness = 10 # 分割线厚度 (像素)
    line_color = [255, 255, 255] # 白色分割线
    
    if layout_mode == 'horizontal':
        # 左右拼接: (W + line + W, H)
        final_w = w * 2 + line_thickness
        final_h = h
        # 创建竖直分割线
        separator = np.full((h, line_thickness, 3), line_color, dtype=np.uint8)
        
    else: # vertical
        # 上下拼接: (W, H + line + H)
        final_w = w
        final_h = h * 2 + line_thickness
        # 创建水平分割线
        separator = np.full((line_thickness, w, 3), line_color, dtype=np.uint8)

    video_size = (final_w, final_h) # VideoWriter 接受 (width, height)
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(video_path, fourcc, fps, video_size)
    
    print(f"Processing {len(scene_tokens)} frames into video (Layout: {layout_mode})...")
    
    for i, token in enumerate(tqdm(scene_tokens)):
        orig_path = os.path.join(args.original_root, f"{token}.npz")
        novel_path = os.path.join(args.novel_root, f"{token}.npz")
        
        img_orig = render_bev_image(orig_path, title=f"Original | Frame {i}")
        img_novel = render_bev_image(novel_path, title=f"Novel | Frame {i}")
        
        # 补全缺失帧
        if img_orig is None: img_orig = np.zeros((h, w, 3), dtype=np.uint8)
        if img_novel is None: img_novel = np.zeros((h, w, 3), dtype=np.uint8)
        
        # --- [关键逻辑] 拼接图片 ---
        if layout_mode == 'horizontal':
            # [左图] | [右图]
            concat_img = np.hstack((img_orig, separator, img_novel))
        else:
            # [上图]
            # ------
            # [下图]
            concat_img = np.vstack((img_orig, separator, img_novel))
        
        # OpenCV 使用 BGR 格式
        concat_img_bgr = cv2.cvtColor(concat_img, cv2.COLOR_RGB2BGR)
        
        video_writer.write(concat_img_bgr)
        
    video_writer.release()
    print(f"Done! Video saved to: {video_path}")

def main():
    parser = argparse.ArgumentParser(description="BEV Trajectory Visualization Tool")
    
    # 模式选择
    parser.add_argument("--mode", type=str, default="scene", choices=["single", "scene"], 
                        help="模式: 'single' (单帧) 或 'scene' (生成视频)")
    
    # [新增] 布局控制参数
    parser.add_argument("--layout", type=str, default="vertical", choices=["horizontal", "vertical"],
                        help="视频拼接布局: 'horizontal' (左右) 或 'vertical' (上下)")
    
    # 路径参数
    parser.add_argument("--original_root", type=str, default="./data/bev_layout/12hz_200_200_mini/val", help="原始 BEV 路径")
    parser.add_argument("--novel_root", type=str, required=True, help="生成的变道 BEV 路径")
    parser.add_argument("--save_dir", type=str, default="./vis_results", help="保存路径")
    
    # 索引参数
    parser.add_argument("--token", type=str, help="[Single模式] Frame Token")
    parser.add_argument("--imageset", type=str, default="./data/nuscenes_mmdet3d-12Hz/nuscenes_mini_advanced_12Hz_infos_val.pkl", 
                        help="[Scene模式] Dataset Info pkl")
    parser.add_argument("--scene_index", type=int, default=0, help="[Scene模式] 场景索引")
    parser.add_argument("--scene_token", type=str, default=None, help="[Scene模式] 场景 Token")

    args = parser.parse_args()
    os.makedirs(args.save_dir, exist_ok=True)

    if args.mode == "single":
        if not args.token:
            print("Error: --mode single requires --token")
            return
        process_single_frame(args)
    
    elif args.mode == "scene":
        if not os.path.exists(args.imageset):
            print(f"Error: Pkl file not found: {args.imageset}")
            return
        process_scene_video(args)

if __name__ == "__main__":
    main()


"""
python visualize_traj_change.py \
  --mode scene \
  --layout vertical \
  --scene_index 0 \
  --novel_root ./data/bev_layout/12hz_mini_left_lane_change/val \
  --original_root ./data/bev_layout/12hz_200_200_mini/val \
  --save_dir ./data/results/bev/vis_video_output

python visualize_traj_change.py \
  --mode scene \
  --layout vertical \
  --scene_index 1 \
  --novel_root ./data/bev_layout/12hz_mini_right_lane_change/val \
  --original_root ./data/bev_layout/12hz_200_200_mini/val \
  --save_dir ./data/results/bev/vis_video_output_right

  
  python visualize_traj_change.py \
  --mode single \
  --token 4cf5d6c3f6ab42aab23f67b5a9782d1a3 \
  --novel_root ./data/bev_layout/12hz_mini_right_lane_change_1/val \
  --original_root ./data/bev_layout/12hz_200_200_mini/val \
  --save_dir ./data/results/bev/vis_single_output_1
"""