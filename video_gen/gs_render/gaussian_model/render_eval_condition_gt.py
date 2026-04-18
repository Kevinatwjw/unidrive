"""
将低分辨率的 Ground Truth (GT) 3D 占据栅格（Occupancy Grid）与 BEV 地图数据融合，
利用 3D Gaussian Splatting (3DGS) 技术，渲染生成 6 个相机视角的 2D 语义图和深度图。
与之前的 gen 脚本不同，这个脚本处理的是GT 数据（通常是 Dense Grid 格式，分辨率较低，
如 200x200x16），而不是稀疏的预测点云。
"""
from tqdm import tqdm
import os
import pickle
import time
import logging
import cv2
import numpy as np
import torch
from gaussian_renderer import apply_depth_colormap, apply_semantic_colormap, render_semantic_depth
from pyquaternion import Quaternion

## 200 occ3d: 该脚本处理的是 Occ3D-nuScenes 数据集格式 (200x200x16 分辨率)
cams = ["CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_RIGHT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_FRONT_LEFT"]


def replace_occ_grid_with_bev(
    input_occ, bevlayout, driva_area_idx=11, bev_replace_idx=[1, 5, 6], occ_replace_new_idx=[17, 18, 19]
):
    """
    【功能】：将 BEV 地图的精细语义融合到 3D 占据栅格中。
    【原理】：3D 占据栅格（特别是 GT）在地面纹理（如车道线）上往往标注不够精细。
             此函数利用高精地图（BEV Layout）的矢量信息，强制替换 3D 栅格中对应位置的语义标签。
    
    参数:
        input_occ: 输入的 3D 占据栅格 (H, W, Z)。
        bevlayout: BEV 语义地图 (C, H, W)。
        self.classes= ['drivable_area','ped_crossing','walkway','stop_line','carpark_area','road_divider','lane_divider','road_block']
        occ road [11] drivable area

        default ped_crossing->18; stop_line->19 (del); roal_divider->20; lane_divider->21
        default shape: input_occ: [200,200,16]; bevlayout: [18,200,200]
    """

    # 1. 提取 BEV 中的特定图层
    # index 5: Road Divider (道路分隔线)
    # index 6: Lane Divider (车道分隔线)
    roal_divider_mask = bevlayout[5, :, :].astype(np.uint8)
    lane_divider_mask = bevlayout[6, :, :].astype(np.uint8)

    # 2. 形态学腐蚀 (Erosion)
    # 注意：这里用了 erode 而不是 dilate。
    # 这通常是因为 GT 的 BEV 线条可能过粗，或者为了让融合后的线条更锐利。
    roal_divider_mask = cv2.erode(roal_divider_mask, np.ones((2, 2), np.uint8))
    lane_divider_mask = cv2.erode(lane_divider_mask, np.ones((2, 2), np.uint8))

    # 更新掩码
    bevlayout[5, :, :] = roal_divider_mask.astype(bool)
    bevlayout[6, :, :] = lane_divider_mask.astype(bool)

    n = len(bev_replace_idx)
    x_max, y_max = input_occ.shape[0], input_occ.shape[1]
    output_occ = input_occ.copy()  # numpy copy() ; tensor clone()

    # 准备替换掩码列表
    bev_replace_mask = []
    for i in range(n):
        bev_replace_mask.append(bevlayout[bev_replace_idx[i]] == 1)

    # 3. 逐柱 (Column-wise) 替换
    # 遍历每个 (x, y) 位置
    for x in range(x_max):
        for y in range(y_max):
            for i in range(n):
                # 如果当前 (x, y) 在 BEV 掩码中有效
                if bev_replace_mask[i][x, y]:
                    occupancy_data = input_occ[x, y, :]
                    # 检查 Z 轴上是否有 "可行驶区域 (drivable_area_idx=11)"
                    # 只有在地面上才进行贴图，避免把悬空的物体也变成了车道线
                    if driva_area_idx in occupancy_data:
                        max_11_index = np.where(occupancy_data == driva_area_idx)
                        output_occ[x, y, max_11_index] = occ_replace_new_idx[i]
    return output_occ


def load_occ_layout(layout_path):
    """加载 BEV Layout 数据 (.npz 格式)"""
    # load layout data
    layout = np.load(open(layout_path, "rb"), encoding="bytes", allow_pickle=True)
    layout = layout["bev_map"]
    return layout


def render_occ_semantic_map(item_data, base_path, occ_base_path, layout_base_path, is_vis=False, logger=None):
    """
    【核心渲染管线】：加载数据 -> 数据融合 -> 3DGS 渲染 -> 保存结果
     dict_keys(['lidar_path', 'token', 'prev', 'next', 'can_bus', 'frame_idx', 'sweeps', 'cams', 'scene_token',
                'lidar2ego_translation', 'lidar2ego_rotation', 'ego2global_translation', 'ego2global_rotation',
                'timestamp', 'occ_gt_path', 'gt_boxes', 'gt_names', 'gt_velocity', 'num_lidar_pts', 'num_radar_pts',
                'valid_flag'])

    """

    sample_token = item_data["token"]

    if logger:
        logger.info(f"{'='*20} Processing Token: {sample_token} {'='*20}")

    # 1. 加载 3D GT Occupancy
    # 注意：GT 数据通常直接存储在 .npz 的 'occ' 键中，已经是体素网格
    # TODO:和从Occ3D中下载的GT数据格式不太一样，使用需要更改
    occ_path = os.path.join(occ_base_path, sample_token + ".npz")
    occ_label = load_occ_gt(occ_path=occ_path)
    occ_label[occ_label == 17] = 0  # 17 -> 0

    # 2. 加载 BEV Layout 并对齐
    layout_path = os.path.join(layout_base_path, sample_token + ".npz")
    bevlayout = load_occ_layout(layout_path=layout_path)
    # [数学原理] 坐标系旋转对齐
    # BEV Layout 和 Occupancy Grid 的坐标系定义可能存在 90 度或 270 度的旋转差异。
    # torch.rot90(..., k=3) 相当于逆时针旋转 270 度（或顺时针 90 度）
    bevlayout = torch.from_numpy(bevlayout.astype(np.float64))
    bevlayout = torch.rot90(bevlayout, k=3, dims=(1, 2))
    bevlayout = bevlayout.numpy()

    semantics = occ_label
    # 融合 BEV 语义到 3D 栅格
    semantics = replace_occ_grid_with_bev(semantics, bevlayout)

    image_shape = (450, 800) # 目标渲染分辨率

    # 3. 构建 3D 几何结构 (Geometry Construction)
    # 将体素网格转换为点云（高斯球中心）
    semantics = torch.from_numpy(semantics.astype(np.float32))  # 200, 200, 16
    # 生成体素中心的世界坐标
    # 范围 x:[-40, 40], y:[-40, 40], z:[-1, 5.4] 是 Occ3D-nuScenes 的标准范围
    xyz = (
        # create_full_center_coords(shape=(200, 200, 16), x_range=(-40.0, 40.0), y_range=(-40.0, 40.0), z_range=(-1, 5.4))
        create_full_center_coords(shape=(200, 200, 16), x_range=(-50.0, 50.0), y_range=(-50.0, 50.0), z_range=(-5, 3.0))
        .view(-1, 3)
        .cuda()
        .float()
    )

    # load semantic data ------------------------------------------------------------------------------
    # 4. 准备 3DGS 属性 (Attributes Preparation)
    # 展平语义标签，用于筛选非空体素
    semantics_gt = semantics.view(-1, 1)  # (200, 200, 16) -> (640000, 16)
    # 掩码：只保留非空体素
    occ_mask = semantics_gt[:, 0] != 0
    semantics_gt = semantics_gt.permute(1, 0)
    # Opacity (不透明度): 非空体素设为 1 (完全不透明)
    opacity = (semantics_gt.clone() != 0).float()
    opacity = opacity.permute(1, 0).cuda()

    # Semantics (语义特征): One-hot Encoding
    # 将整数标签转换为 20 维的 One-hot 向量，用于光栅化插值
    semantics = torch.zeros((20, semantics_gt.shape[1])).cuda().float()
    color = torch.zeros((3, semantics_gt.shape[1])).cuda()
    for i in range(20):
        semantics[i] = semantics_gt == i

    # Gaussian 属性赋值
    rgb = color.permute(1, 0).float()                   # RGB 颜色 (此处全黑，实际渲染用 feat)
    feat = semantics.permute(1, 0).float()              # 语义特征 (用于渲染语义图)
    rot = torch.zeros((xyz.shape[0], 4)).cuda().float() # 旋转: 单位四元数 [1, 0, 0, 0]
    rot[:, 0] = 1

    # [关键] 缩放 (Scale)
    # 体素是立方体，高斯是椭球。这里将 scale 设为 0.2。
    # 由于体素间距是 0.4m (80m/200)，0.2 相当于半径，正好填满体素空间，防止重叠过多或空隙。
    scale = torch.ones((xyz.shape[0], 3)).cuda().float() * 0.2

    camera_semantic = []
    camera_depth = []
    # 确保输出路径存在
    if not os.path.exists(os.path.join(base_path, sample_token)):
        os.makedirs(os.path.join(base_path, sample_token))
    sem_data_all_path = os.path.join(base_path, sample_token, "semantic.npz")
    depth_data_all_path = os.path.join(base_path, sample_token, "depth_data.npz")

    # 5. 循环渲染 6 个相机视角
    for cam in cams:
        cam_info = item_data["cams"][cam]
        # 内参矩阵 (Intrinsics)
        camera_intrinsic = np.eye(3).astype(np.float32)
        camera_intrinsic[:3, :3] = cam_info["camera_intrinsics"]
        camera_intrinsic = torch.from_numpy(camera_intrinsic).cuda().float()
        # 外参矩阵 (Extrinsics)
        # 这里的矩阵代表 Sensor (Camera) -> Ego 的变换
        c2e = Quaternion(cam_info["sensor2ego_rotation"]).transformation_matrix
        c2e[:3, 3] = np.array(cam_info["sensor2ego_translation"])
        c2e = torch.from_numpy(c2e).cuda().float()

        camera_extrinsic = c2e
        # 内参下采样: 原始图片可能是 1600x900，这里渲染 800x450，所以内参除以 2
        camera_intrinsic[0][0] = camera_intrinsic[0][0] / 2
        camera_intrinsic[1][1] = camera_intrinsic[1][1] / 2
        camera_intrinsic[0][2] = camera_intrinsic[0][2] / 2
        camera_intrinsic[1][2] = camera_intrinsic[1][2] / 2
        # [核心调用] 3DGS 渲染
        # render 函数内部会将 3D 高斯投影到 2D 图像平面
        # 这里的 xyz 坐标是在 Ego 坐标系下的（create_full_center_coords 生成的就是以 Ego 为中心的 Grid）
        # 而 camera_extrinsic 也是相对于 Ego 的，所以坐标系是匹配的。
        render_pkg = render_semantic_depth(
            camera_extrinsic,
            camera_intrinsic,
            image_shape,
            xyz[occ_mask],
            rgb[occ_mask],
            feat[occ_mask],
            rot[occ_mask],
            scale[occ_mask],
            opacity[occ_mask],
            bg_color=[0, 0, 0],
        )

        render_pkg["render_color"]
        render_semantic = render_pkg["render_feat"]
        render_depth = render_pkg["render_depth"]
        render_pkg["render_alpha"]

        if logger:
            # 1. 深度图统计
            d_val = render_depth.detach().cpu().numpy()
            d_min, d_max, d_mean = np.min(d_val), np.max(d_val), np.mean(d_val)
            
            # 2. 语义图统计
            # 获取当前视角包含的语义类别 ID
            sem_val = torch.max(render_semantic, dim=0)[1].squeeze().cpu().numpy()
            unique_classes = np.unique(sem_val)
            
            # 记录信息
            logger.info(f"[Camera: {cam}]")
            logger.info(f"  -> Depth Stats   : Min={d_min:.4f}, Max={d_max:.4f}, Mean={d_mean:.4f}")
            logger.info(f"  -> Semantic Class: Found {len(unique_classes)} classes. IDs: {unique_classes}")

        if is_vis:
            if not os.path.exists(os.path.join(base_path, sample_token, "semantic_color")):
                os.makedirs(os.path.join(base_path, sample_token, "semantic_color"))
            sem_save_path = os.path.join(base_path, sample_token, "semantic_color", cam + ".png")
            with open(sem_save_path, "wb") as f:
                data = apply_semantic_colormap(render_semantic).cpu().permute(1, 2, 0).detach().numpy() * 255
                f.write(cv2.imencode(".png", data)[1])

            if not os.path.exists(os.path.join(base_path, sample_token, "depth_color")):
                os.makedirs(os.path.join(base_path, sample_token, "depth_color"))
            depth_save_path = os.path.join(base_path, sample_token, "depth_color", cam + ".png")
            with open(depth_save_path, "wb") as f:
                render_depth = torch.clamp(render_depth, min=0.1, max=40.0)
                data = apply_depth_colormap(render_depth).cpu().permute(1, 2, 0).detach().numpy() * 255
                f.write(cv2.imencode(".png", data)[1])

        semantic = torch.max(render_semantic, dim=0)[1].squeeze().cpu().numpy().astype(np.int8)
        camera_semantic.append(semantic)

        depth_data = render_depth[0].detach().cpu().numpy()
        camera_depth.append(depth_data)

    ################################### update object to local ####################################
    # 6. 保存所有相机的结果到 .npz
    # np.savez(sem_data_all_path, camera_semantic)
    # np.savez(depth_data_all_path, camera_depth)
    np.savez(sem_data_all_path, *camera_semantic) 
    np.savez(depth_data_all_path, *camera_depth)

    if logger:
        logger.info(f"Saved .npz artifacts:")
        logger.info(f"  -> Semantic: {sem_data_all_path}")
        logger.info(f"  -> Depth   : {depth_data_all_path}")

    # print(f"Rendered {sample_token} to {base_path}{sample_token}")


def load_occ_gt(occ_path: str):
    """加载 GT Occupancy 数据"""
    layout = np.load(open(occ_path, "rb"), encoding="bytes", allow_pickle=True)
    # GT 数据通常在 'occ' 键下
    layout = layout["occ"]
    return layout


def create_full_center_coords(shape, x_range, y_range, z_range):
    """
    生成规则体素网格的中心坐标。
    输出 tensor 形状为 (W, H, D, 3) -> view 后为 (N, 3)
    """
    x = torch.linspace(x_range[0], x_range[1], shape[0]).view(-1, 1, 1).expand(shape)
    y = torch.linspace(y_range[0], y_range[1], shape[1]).view(1, -1, 1).expand(shape)
    z = torch.linspace(z_range[0], z_range[1], shape[2]).view(1, 1, -1).expand(shape)

    center_coords = torch.stack((x, y, z), dim=-1)

    return center_coords


if __name__ == "__main__":

    from argparse import ArgumentParser

    parser = ArgumentParser()
    # parser.add_argument("--index_list", nargs="+", type=int, default=[0])
    # ------------------ 修改点 1：将 default=[0] 改为 default=None ------------------
    parser.add_argument("--index_list", nargs="+", type=int, default=None)
    # -----------------------------------------------------------------------------
    parser.add_argument("--dataset_path", type=str, default="./data/nuScenes/")
    parser.add_argument("--occ_path", type=str, default="./data/occ_data/")
    parser.add_argument("--layout_path", type=str, default="./data/layout/")
    parser.add_argument("--render_path", type=str, default="./data/occ_render_map/")
    parser.add_argument("--vis", action="store_true")
    parser.add_argument("--log_dir", type=str, default="./video_gen/log", help="Directory to save log files")
    args = parser.parse_args()

    # 1. 确保日志目录存在
    if not os.path.exists(args.log_dir):
        os.makedirs(args.log_dir, exist_ok=True)

    # 2. 提取实验标识 (从路径中提取文件夹名，去除末尾斜杠)
    layout_exp_name = os.path.basename(os.path.normpath(args.layout_path))
    occ_exp_name = os.path.basename(os.path.normpath(args.occ_path))
    current_time = time.strftime("%Y%m%d_%H%M%S")

    # 3. 构造日志文件名：render_gt_{Layout名}_{Occ名}_{时间}.log
    log_filename = f"render_gt_{layout_exp_name}_vs_{occ_exp_name}_{current_time}.log"
    log_filepath = os.path.join(args.log_dir, log_filename)

    # 4. 配置 Logger
    logger = logging.getLogger("RenderLogger")
    logger.setLevel(logging.INFO)
    
    # 文件处理器 (写入文件)
    file_handler = logging.FileHandler(log_filepath, mode='w')
    file_handler.setLevel(logging.INFO)
    
    # 格式化
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    
    logger.addHandler(file_handler)

    # 记录实验配置头信息
    logger.info("=== Rendering Experiment Started ===")
    logger.info(f"Command Args: {args}")
    logger.info(f"OCC Input Source: {args.occ_path}")
    logger.info(f"Layout Input Source: {args.layout_path}")
    logger.info(f"Output Render Path: {args.render_path}")
    logger.info("=====================================")
    
    print(f"Logging to: {log_filepath}")

    # render train data
    # 配置文件路径
    # train_pkl_path = os.path.join(args.dataset_path, "nuscenes_advanced_12Hz_infos_val.pkl")
    train_pkl_path = "./data/nuscenes_mmdet3d-12Hz/nuscenes_mini_advanced_12Hz_infos_val.pkl"
    render_base_path = os.path.join(args.render_path, "val")
    occ_base_path = os.path.join(args.occ_path, "val")
    layout_base_path = os.path.join(args.layout_path, "val")

    data = pickle.load(open(train_pkl_path, "rb"))
    items_data = data["infos"]

    all_train_items = len(items_data)
    index_list = args.index_list
    # ------------------ 修改点 2：添加自动全量判断逻辑 ------------------
    if args.index_list is None:
        print(f"检测到未输入 index_list，即将处理验证集全部 {all_train_items} 帧数据...")
        index_list = range(all_train_items)
    else:
        index_list = args.index_list
    # ------------------------------------------------------------------
    for index in tqdm(index_list, desc="Processing Scenes", unit="frame", dynamic_ncols=True):
        try:
            item = items_data[index]
            render_occ_semantic_map(
                item, render_base_path, occ_base_path=occ_base_path, layout_base_path=layout_base_path, is_vis=args.vis, logger=logger
            )

        except Exception as e:
            err_msg = f"Error processing index {index}: {e}"
            tqdm.write(err_msg)
            # [新增] 记录错误到日志
            logger.error(err_msg, exc_info=True)
            with open("./error_list.txt", "a") as f:
                f.write(str(index) + "\n")
            continue

        with open("./success_list.txt", "a") as f:
            f.write(str(index) + "\n")
    logger.info("=== Rendering Experiment Finished ===")

"""
# 运行渲染脚本
python gs_render/render_eval_condition_gt.py \
    --dataset_path ./data/nuscenes/ \
    --occ_path ./data/results/occupancy/eval_results_mini_800_800_12Hz_left_lane_change \
    --layout_path ./data/bev_layout/12hz_mini_left_lane_change \
    --render_path ./data/results/video/render_maps_gen_left_lane_change_1 \
    --log_dir ./log \
    --vis
python gs_render/gaussian_model/render_eval_condition_gt.py \
    --dataset_path ./data/nuscenes/ \
    --occ_path ./data/results/occupancy/eval_results_mini_800_800_12Hz_left_lane_change \
    --layout_path ./data/bev_layout/12hz_mini_left_lane_change \
    --render_path ./data/results/video/render_maps_gen_left_lane_change_1 \
    --log_dir ./log \
    --vis
"""