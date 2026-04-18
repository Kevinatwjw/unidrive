import argparse
import os
import pickle
import numpy as np
from pyvirtualdisplay import Display
from tqdm import tqdm
import cv2
display = Display(visible=False, size=(1280, 1024))
display.start()
import mayavi
from mayavi import mlab

mlab.options.offscreen = True


def draw_nusc_occupancy(
    pointcloud,
    save_folder=None,
    ori_name=None
    # cat_save_file=None,
):

    x = pointcloud[:, 0]  # x position of point
    y = pointcloud[:, 1]  # y position of point
    z = pointcloud[:, 2]  # z position of point

    # r = pointcloud[:, 3]  # reflectance value of point
    d = np.sqrt(x ** 2 + y ** 2)  # Map Distance from sensor
    np.degrees(np.arctan(z / d))
    vals = "-height"
    if vals == "height":
        col = z
    else:
        col = d
    fig = mlab.figure(size=(2560, 1440), bgcolor=(1, 1, 1))
    mayavi.mlab.points3d(
        x,
        y,
        z,
        col,  # Values used for Color
        mode="cube",
        colormap="copper",  # 'bone', 'copper', 'gnuplot'
        # color=(1, 1, 1),   # Used a fixed (r,g,b) instead
        figure=fig,
        scale_mode="none",
        scale_factor=0.25,
    )

    scene = fig.scene

    os.makedirs(save_folder, exist_ok=True)
    visualize_keys = ["DRIVING_VIEW", "BIRD_EYE_VIEW"]

    for i in range(2):
        # bird-eye-view and facing front
        if i == 2:
            scene.camera.position = [0.75131739, -35.08337438, 16.71378558]
            scene.camera.focal_point = [0.75131739, -34.21734897, 16.21378558]
            scene.camera.view_angle = 40.0
            scene.camera.view_up = [0.0, 0.0, 1.0]
            scene.camera.clipping_range = [0.01, 300.0]
            scene.camera.compute_view_plane_normal()
            scene.render()

        # bird-eye-view
        else:
            scene.camera.position = [0.75131739, 0.78265103, 93.21378558]
            scene.camera.focal_point = [0.75131739, 0.78265103, 92.21378558]
            scene.camera.view_angle = 40.0
            scene.camera.view_up = [0.0, 1.0, 0.0]
            scene.camera.clipping_range = [0.01, 400.0]
            scene.camera.compute_view_plane_normal()
            scene.render()
        
        save_file = os.path.join(save_folder, visualize_keys[i], ori_name)
        print(save_file)

        os.makedirs(os.path.dirname(save_file), exist_ok=True)

        mlab.savefig(save_file)

    mlab.close()

def create_video_from_images(image_folder, info_file, output_video_dir, fps=12):
    print(f"Loading info file from {info_file}...")
    with open(info_file, 'rb') as f:
        infos = pickle.load(f)

    # 1. 解析 Info 文件结构
    # 目标结构: List[ (scene_name, List[FrameTuple]) ]
    # FrameTuple: (token, info_dict)
    scenes_list = []

    if isinstance(infos, list) and len(infos) > 0 and isinstance(infos[0], list):
        print("Detected structure: Converted Info (List of Scenes).")
        for i, scene_frames in enumerate(infos):
            scene_name = f"Scene_{i:03d}"
            scenes_list.append((scene_name, scene_frames))

    elif isinstance(infos, dict) or (isinstance(infos, list) and isinstance(infos[0], dict)):
        print("Detected structure: Standard Dict/List Info.")
        flat_infos = infos['infos'] if isinstance(infos, dict) else infos
        # Group by scene_token
        temp_scenes = {}
        for info in flat_infos:
            s_token = info.get('scene_token', 'unknown')
            if s_token not in temp_scenes: temp_scenes[s_token] = []
            # 构造统一的 tuple 结构 (token, info_dict)
            temp_scenes[s_token].append((info['token'], info))
        
        for s_token, frames in temp_scenes.items():
            scenes_list.append((s_token, frames))
    else:
        print("Error: Unknown info file structure.")
        return

    visualize_keys = ["DRIVING_VIEW", "BIRD_EYE_VIEW"]
    os.makedirs(output_video_dir, exist_ok=True)
    
    print(f"Processing {len(scenes_list)} scenes...")

    # 2. 遍历场景生成视频
    for scene_name, frames in tqdm(scenes_list, desc="Generating Videos"):
        
        # [关键步骤 A] 按时间戳排序
        # x[1] 是 info_dict, 获取 'timestamp'
        try:
            frames.sort(key=lambda x: x[1]['timestamp'])
        except KeyError:
            print(f"Warning: No timestamp found in {scene_name}, using list order.")

        for view_type in visualize_keys:
            img_dir = os.path.join(image_folder, view_type)
            if not os.path.exists(img_dir):
                continue

            # [关键步骤 B] 构建文件名索引映射 (Token -> Filename)
            # 这一步只需对每个文件夹做一次，或者每个场景做一次
            # 解决文件名是 {SampleToken}-{LidarToken}.png 的问题
            all_files = os.listdir(img_dir)
            token_map = {}
            for f in all_files:
                if not f.endswith(".png"): continue
                
                # 去除扩展名
                name_body = f.replace(".png", "")
                
                # 如果包含 '-', 说明是组合 Token
                if '-' in name_body:
                    parts = name_body.split('-')
                    # 将分割出来的每一部分都映射到该文件名
                    # 这样无论是 SampleToken 还是 LidarToken 都能查到文件
                    for p in parts:
                        token_map[p] = f
                else:
                    # 单一 Token
                    token_map[name_body] = f

            # [关键步骤 C] 匹配图片
            valid_images = []
            for item in frames:
                # item 是 (token, info_dict)
                sample_token = item[0]
                info_dict = item[1]
                
                found_file = None
                
                # 尝试匹配 SampleToken
                if sample_token in token_map:
                    found_file = token_map[sample_token]
                
                # 如果没找到，尝试匹配 LidarToken (如果 info 中有的话)
                elif 'lidar_top_data_token' in info_dict:
                    lidar_token = info_dict['lidar_top_data_token']
                    if lidar_token in token_map:
                        found_file = token_map[lidar_token]
                
                # 如果还没找到，尝试匹配 'data' 字典里的 LIDAR_TOP token
                elif 'data' in info_dict and 'LIDAR_TOP' in info_dict['data']:
                     lidar_token = info_dict['data']['LIDAR_TOP']
                     if lidar_token in token_map:
                        found_file = token_map[lidar_token]

                if found_file:
                    valid_images.append(os.path.join(img_dir, found_file))

            # 如果没有找到足够图片，跳过
            if len(valid_images) == 0:
                continue

            # 读取第一帧尺寸
            first_img = cv2.imread(valid_images[0])
            if first_img is None: continue
            height, width, _ = first_img.shape
            size = (width, height)

            # 写入视频
            video_name = f"{scene_name}_{view_type}.mp4"
            video_path = os.path.join(output_video_dir, video_name)
            
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(video_path, fourcc, fps, size)

            for img_path in valid_images:
                img = cv2.imread(img_path)
                if img is not None:
                    out.write(img)
            
            out.release()
    
    print(f"Videos saved to {output_video_dir}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="")
    parser.add_argument("--pred_dir", default="lidar//pred//")
    parser.add_argument("--save_path", default="lidar//pred//vis")
    parser.add_argument("--create_video", action="store_true", help="If true, stitch images into videos by scene")
    parser.add_argument("--info_file", type=str, default=None, help="Path to .pkl info file")
    parser.add_argument("--fps", type=int, default=12, help="Frames per second")
    args = parser.parse_args()

    # exp_v2
    # point_cloud_range = [-51.2, -51.2, -5.0, 51.2, 51.2, 3.0]
    # occ_size = [256, 256, 32]
    
    # exp_v3
    point_cloud_range = [-50.0, -50.0, -5.0, 50.0, 50.0, 3]
    occ_size = [200, 200, 16]
    
    voxel_x = (point_cloud_range[3] - point_cloud_range[0]) / occ_size[0]
    voxel_y = (point_cloud_range[4] - point_cloud_range[1]) / occ_size[1]
    voxel_z = (point_cloud_range[5] - point_cloud_range[2]) / occ_size[2]
    voxel_size = [voxel_x, voxel_y, voxel_z]

    # noqa
    constant_f = 0.0055
    sample_files = os.listdir(args.pred_dir)
    save_path = args.save_path

    # 获取所有 .npy 文件
    if os.path.exists(args.pred_dir):
        sample_files = [f for f in os.listdir(args.pred_dir) if f.endswith('.npy')]
    else:
        print(f"Warning: Pred dir {args.pred_dir} does not exist.")
        sample_files = []
    
    # 1. 生成图片
    if len(sample_files) > 0:
        print(f"Rendering {len(sample_files)} point clouds...")
        for filename in tqdm(sample_files):
            # 检查图片是否已经存在，如果存在跳过渲染（节省时间）
            # 注意：如果需要重新渲染请注释掉下面这两行
            target_png = os.path.join(args.save_path, "DRIVING_VIEW", filename.replace(".npy", ".png"))
            if os.path.exists(target_png): continue

            pointcloud = np.load(os.path.join(args.pred_dir, filename))
            
            # 过滤范围外的点
            if pointcloud.shape[0] > 0 and pointcloud.shape[1] >= 3:
                 mask = (pointcloud[:, 0] >= point_cloud_range[0]) & (pointcloud[:, 0] <= point_cloud_range[3]) & \
                        (pointcloud[:, 1] >= point_cloud_range[1]) & (pointcloud[:, 1] <= point_cloud_range[4])
                 pointcloud = pointcloud[mask]

            draw_nusc_occupancy(
                pointcloud=pointcloud, 
                save_folder=save_path, 
                # ------------- 修改开始 -------------
                # 原代码（删除或注释掉）：
                # ori_name=filename.split("//")[-1].split("_")[0] + ".npy"UniScene-Unified-Occupancy-centric-Driving-Scene-Generation/data/results/lidar/generated_lidar_12hz_output/eval/nuScenes_nksr_occ_val_mini.json/exp_v1/final_result/data/pred
                
                # 新代码：直接将 .npy 替换为 .png，这样 Mayavi 就会保存为图片
                ori_name=filename.replace(".npy", ".png")
                # ------------- 修改结束 -------------
            )

    # 2. 生成视频
    if args.create_video:
        if args.info_file is None or not os.path.exists(args.info_file):
            print("Error: --info_file is required for video generation.")
        else:
            video_dir = os.path.join(os.path.dirname(args.save_path), "videos")
            create_video_from_images(args.save_path, args.info_file, video_dir, fps=args.fps)

"""
python ./visualize_nuscenes_lidar.py \
  --pred_dir "./data/results/lidar/generated_lidar_12hz_output_200_200_16/eval/nuScenes_nksr_occ_val_mini.json/exp_v3/final_result/data/pred" \
  --save_path "./data/results/lidar/generated_lidar_12hz_output_200_200_16/eval/nuScenes_nksr_occ_val_mini.json/exp_v3/vis_results_lidar/pred" \
  --create_video \
  --info_file "./data/infos/nuscenes_mini_advanced_12Hz_infos_val_converted.pkl" \
  --fps 12

python ./visualize_nuscenes_lidar.py \
  --pred_dir "../data/results/lidar/generated_lidar_12hz_output/eval/nuScenes_nksr_occ_val_mini.json/exp_v2/final_result/data/gt" \
  --save_path "../data/results/lidar/generated_lidar_12hz_output/eval/nuScenes_nksr_occ_val_mini.json/exp_v2/vis_results_lidar/gt"
"""