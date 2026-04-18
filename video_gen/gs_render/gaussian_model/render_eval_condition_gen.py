"""
将高分辨率的 3D 稀疏点云数据（通常来自生成模型或 NKSR 重建），融合 BEV 地图信息后，
利用 3D Gaussian Splatting (3DGS) 的光栅化技术，渲染成 6 个相机视角的 2D 语义图和深度图。
"""

import copy
import os
import pickle

import cv2
import numba as nb
import numpy as np
import open3d
import torch
from gaussian_renderer import apply_depth_colormap, apply_semantic_colormap, render_semantic_depth
from pyquaternion import Quaternion

## 800 nksr:800x800 分辨率、经 NKSR 重建的数据设计的

cams = ["CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_RIGHT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_FRONT_LEFT"]


def replace_occ_grid_with_bev(
    input_occ, bevlayout, driva_area_idx=11, bev_replace_idx=[1, 5, 6], occ_replace_new_idx=[17, 18, 19]
):
    """
    【功能】：将 BEV布局中的精细语义“贴”到 3D 占据栅格上。
    【原理】：3D 占据栅格通常对细长的车道线建模较差，而 BEV 地图包含精确的矢量信息。
             这里通过简单的掩码替换，将 BEV 的语义强制覆盖到 3D 地面上。
    """
    # self.classes= ['drivable_area','ped_crossing','walkway','stop_line','carpark_area','road_divider','lane_divider','road_block']
    # occ road [11] drivable area

    # default ped_crossing->18; stop_line->19 (del); roal_divider->20; lane_divider->21
    # default shape: input_occ: [200,200,16]; bevlayout: [18,200,200]
    # 1. 获取特定类别的 BEV 掩码 (Road Divider, Lane Divider)
    roal_divider_mask = bevlayout[5, :, :].astype(np.uint8)
    lane_divider_mask = bevlayout[6, :, :].astype(np.uint8)

    # 2. 膨胀操作 (Dilation): 让细线变粗，防止渲染时看不清
    roal_divider_mask = cv2.dilate(roal_divider_mask, np.ones((3, 3), np.uint8))
    lane_divider_mask = cv2.dilate(lane_divider_mask, np.ones((3, 3), np.uint8))
    # 更新回 layout
    bevlayout[5, :, :] = roal_divider_mask.astype(bool)
    bevlayout[6, :, :] = lane_divider_mask.astype(bool)

    n = len(bev_replace_idx)
    x_max, y_max = input_occ.shape[0], input_occ.shape[1]
    output_occ = input_occ.copy()  # numpy copy() ; tensor clone()
    bev_replace_mask = []

    # 准备替换掩码
    for i in range(n):
        bev_replace_mask.append(bevlayout[bev_replace_idx[i]] == 1)
    # 3. 逐像素遍历与替换
    # 如果当前位置是“可行驶区域(11)”，且 BEV 地图在对应位置有更精细的标签（如车道线），则替换标签
    for x in range(x_max):
        for y in range(y_max):
            for i in range(n):
                if bev_replace_mask[i][x, y]:
                    occupancy_data = input_occ[x, y, :]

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


def render_occ_semantic_map(item_data, base_path, occ_base_path, layout_base_path, is_vis=False):
    """
    【核心函数】：执行完整的渲染流程。
    输入：
        item_data: 包含当前帧的元数据（Pose, 相机参数等）。
        *_base_path: 各类数据路径。

    # dict_keys(['lidar_path', 'token', 'prev', 'next', 'can_bus', 'frame_idx', 'sweeps', 'cams', 'scene_token',
    #            'lidar2ego_translation', 'lidar2ego_rotation', 'ego2global_translation', 'ego2global_rotation',
    #            'timestamp', 'occ_gt_path', 'gt_boxes', 'gt_names', 'gt_velocity', 'num_lidar_pts', 'num_radar_pts',
    #            'valid_flag'])

    # occ_base_path = "gs_render/data/GT_occupancy/dense_voxels_with_semantic/"
    # layout_base_path = "nuscenes/12hz_bevlayout_800_800/"
    """

    is_vis = True   # 强制开启可视化以便调试

    sample_token = item_data["token"]
    lidar_token = os.listdir(os.path.join(occ_base_path, sample_token))[0][:-4]

    # 1. 加载并体素化 Occupancy 数据
    # 注意：这里 grid_size 是 800x800x64，属于高分辨率
    occ_path = os.path.join(occ_base_path, sample_token, lidar_token + ".npy")
    # [关键] load_occ_gt 内部会将稀疏点云转换为稠密体素网格
    occ_label = load_occ_gt(occ_path=occ_path, grid_size=np.array([800, 800, 64]))

    # 2. 加载 BEV Layout 并融合
    layout_path = os.path.join(layout_base_path, sample_token + ".npz")
    bevlayout = load_occ_layout(layout_path=layout_path)

    semantics = occ_label

    # 将 BEV 语义融合进 Occupancy
    semantics = replace_occ_grid_with_bev(semantics, bevlayout)

    image_shape = (450, 800)    # 输出图像分辨率

    # 3. 坐标转换：体素空间 -> 世界空间 -> 局部 LiDAR 空间
    semantics = torch.from_numpy(semantics.astype(np.float32))  # 200, 200, 16
    # 生成 800x800x64 网格的中心坐标 (Grid Coords)
    xyz = create_full_center_coords(shape=(800, 800, 64)).view(-1, 3).cuda().float()
    # 构造变换矩阵 Lidar -> Ego (车身坐标系)
    l2e = Quaternion(item_data["lidar2ego_rotation"]).transformation_matrix
    l2e[:3, 3] = np.array(item_data["lidar2ego_translation"])
    l2e = torch.from_numpy(l2e).cuda().float()
    # 将网格点从 Ego 坐标系转换回 LiDAR 原始点云空间 (逆变换逻辑似乎有点混淆，见下文解释)
    # 这里的逻辑主要是为了对齐点云和语义
    xyz = l2e[:3, :3] @ xyz.t() + l2e[:3, 3:4]
    xyz = xyz.t()

    # add for filter floaters
    # 4. 点云去噪 (Statistical Outlier Removal)
    # 将稠密体素转为点云列表，只保留非空点
    semantics_gt = semantics.view(-1, 1)  # (512, 512, 40) -> (10485760, 16)
    occ_mask = semantics_gt[:, 0] != 0
    pts = xyz[occ_mask].clone().cpu().numpy()
    colors = np.ones_like(pts)

    # 使用 Open3D 进行统计滤波，去除离群噪点 (Floaters)
    # 这对于生成模型产生的数据非常重要，因为生成的 Occupancy 往往含有噪声
    pcd = open3d.geometry.PointCloud()
    pcd.points = open3d.utility.Vector3dVector(pts)
    pcd.colors = open3d.utility.Vector3dVector(colors)
    pcd, idx = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=0.5)
    # 将清洗后的点转换回 Tensor
    inlier_xyz = torch.from_numpy(np.array(pcd.points))  # (n,3)
    # 逆变换：世界/Ego -> Lidar 坐标系，用于计算体素索引
    inlier_xyz_lidar = (
        torch.inverse(l2e) @ torch.hstack([inlier_xyz, torch.ones(inlier_xyz.shape[0], 1)]).cuda().float().T
    )
    inlier_xyz = inlier_xyz_lidar[:3, :].T
    # 5. 更新语义掩码 (Masking)
    # 根据去噪后的点坐标，反算回体素索引，生成一个新的掩码
    # 目的是在原始体素网格中把那些被判定为噪声的体素置零
    pc_range = [-50.0, -50.0, -5, 50.0, 50.0, 3]
    inlier_idx = torch.vstack(
        [
            torch.clamp(800 * (inlier_xyz[:, 0] - pc_range[0]) / (pc_range[3] - pc_range[0]), 0, 800 - 1),
            torch.clamp(800 * (inlier_xyz[:, 1] - pc_range[1]) / (pc_range[4] - pc_range[1]), 0, 800 - 1),
            torch.clamp(64 * (inlier_xyz[:, 2] - pc_range[2]) / (pc_range[5] - pc_range[2]), 0, 64 - 1),
        ]
    ).long()

    filter_mask = torch.zeros((800, 800, 64)).cuda()
    filter_mask[inlier_idx[0, :], inlier_idx[1, :], inlier_idx[2, :]] = 1.0
    # 将被滤除的点语义设为 0
    semantics[filter_mask.cpu() < 1] = 0

    # load semantic data ------------------------------------------------------------------------------
    # 6. 准备 3DGS 渲染所需属性
    # 再次提取非空点（此时已去噪）
    semantics_gt = semantics.view(-1, 1)  # (200, 200, 16) -> (640000, 16)
    occ_mask = semantics_gt[:, 0] != 0
    semantics_gt = semantics_gt.permute(1, 0)
    # Opacity (不透明度): 有语义的点设为 1，其他为 0
    opacity = (semantics_gt.clone() != 0).float()
    opacity = opacity.permute(1, 0).cuda()

    # Semantics (语义特征): One-hot 编码
    # 将整数标签转换为 20 维的 One-hot 向量
    semantics = torch.zeros((20, semantics_gt.shape[1])).cuda().float()
    color = torch.zeros((3, semantics_gt.shape[1])).cuda()
    for i in range(20):
        semantics[i] = semantics_gt == i

    # 准备 Gaussian 属性
    rgb = color.permute(1, 0).float()
    feat = semantics.permute(1, 0).float()
    rot = torch.zeros((xyz.shape[0], 4)).cuda().float()
    rot[:, 0] = 1
    scale = torch.ones((xyz.shape[0], 3)).cuda().float() * 0.125

    camera_semantic = []
    camera_depth = []
    # 确保输出目录存在
    if not os.path.exists(os.path.join(base_path, sample_token)):
        os.makedirs(os.path.join(base_path, sample_token))
    sem_data_all_path = os.path.join(base_path, sample_token, "semantic.npz")
    depth_data_all_path = os.path.join(base_path, sample_token, "depth_data.npz")

    # 7. 循环渲染 6 个相机视角
    for cam in cams:
        cam_info = item_data["cams"][cam]
        # 构建内参矩阵 (Intrinsics)
        camera_intrinsic = np.eye(3).astype(np.float32)
        camera_intrinsic[:3, :3] = cam_info["camera_intrinsics"]
        camera_intrinsic = torch.from_numpy(camera_intrinsic).cuda().float()

        # 构建外参矩阵 (Extrinsics: Sensor -> Ego)
        # 注意：这里的 render 函数通常需要 World -> Camera 的矩阵
        # 代码中 c2e 代表 Camera -> Ego。如果在 Ego 坐标系下渲染，这相当于 Camera Pose。
        c2e = Quaternion(cam_info["sensor2ego_rotation"]).transformation_matrix
        c2e[:3, 3] = np.array(cam_info["sensor2ego_translation"])
        c2e = torch.from_numpy(c2e).cuda().float()

        camera_extrinsic = c2e

        # 下采样内参 (因为渲染分辨率可能与原始图像不同)
        camera_intrinsic[0][0] = camera_intrinsic[0][0] / 2
        camera_intrinsic[1][1] = camera_intrinsic[1][1] / 2
        camera_intrinsic[0][2] = camera_intrinsic[0][2] / 2
        camera_intrinsic[1][2] = camera_intrinsic[1][2] / 2

        # [核心调用] 3DGS 渲染
        # 将 3D 点云投影到当前相机平面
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
        # 获取渲染结果
        render_pkg["render_color"]
        render_semantic = render_pkg["render_feat"]
        render_depth = render_pkg["render_depth"]
        render_pkg["render_alpha"]

        # 可视化保存逻辑 (保存为 jpg 图片)
        if is_vis:
            if not os.path.exists(os.path.join(base_path, sample_token, "semantic_color")):
                os.makedirs(os.path.join(base_path, sample_token, "semantic_color"))
            sem_save_path = os.path.join(base_path, sample_token, "semantic_color", cam + ".jpg")
            with open(sem_save_path, "wb") as f:
                data = apply_semantic_colormap(render_semantic).cpu().permute(1, 2, 0).detach().numpy() * 255
                f.write(cv2.imencode(".jpg", data)[1])

            if not os.path.exists(os.path.join(base_path, sample_token, "depth_color")):
                os.makedirs(os.path.join(base_path, sample_token, "depth_color"))
            depth_save_path = os.path.join(base_path, sample_token, "depth_color", cam + ".jpg")
            with open(depth_save_path, "wb") as f:
                # TODO:为什么是40
                render_depth = torch.clamp(render_depth, min=0.1, max=40.0)
                data = apply_depth_colormap(render_depth).cpu().permute(1, 2, 0).detach().numpy() * 255
                f.write(cv2.imencode(".jpg", data)[1])
        # 将语义特征图转为类别索引图 (Argmax)
        semantic = torch.max(render_semantic, dim=0)[1].squeeze().cpu().numpy().astype(np.int8)
        camera_semantic.append(semantic)

        depth_data = render_depth[0].detach().cpu().numpy()
        camera_depth.append(depth_data)

    ################################### update object to local ####################################
    # 8. 保存最终的 .npz 数据
    # np.savez(sem_data_all_path, camera_semantic)
    # np.savez(depth_data_all_path, camera_depth)
    np.savez(sem_data_all_path, *camera_semantic) 
    np.savez(depth_data_all_path, *camera_depth)
    print(f"Rendered {sample_token} to {base_path}/{sample_token}")


def load_occ_gt(occ_path, grid_size=np.array([200, 200, 16]), unoccupied=0):
    """
    【重要功能】：读取稀疏点云格式的 Occupancy，并体素化为稠密网格。
    输入：
        occ_path: .npy 文件，存储稀疏点 [N, 4]，前3列是坐标，第4列是 label。
    """

    # 1. 读取稀疏点数据
    #  [z y x cls] or [z y x vx vy vz cls]
    pcd = np.load(open(occ_path, "rb"), encoding="bytes", allow_pickle=True) 
    pcd_label = pcd[..., -1:]  # [N, 1] 提取标签
    pcd_label[pcd_label == 0] = 255 # 0 通常是空，先标记为 255 避免混淆

    # 2. 坐标变换：体素坐标 -> 世界坐标 -> 体素坐标
    # 注意：这里有一个从 voxel2world 再 world2voxel 的过程，看似多余
    # 实际上可能是为了应用特定的坐标偏移或缩放 (bevdet augmentation style)
    pcd_np_cor = voxel2world(pcd[..., [0, 1, 2]] + 0.5)  # x y z
    # bevdet augmentation
    pcd_np_cor = world2voxel(pcd_np_cor)

    # 3. 裁剪越界点
    # make sure the point is in the grid
    pcd_np_cor = np.clip(pcd_np_cor, np.array([0, 0, 0]), grid_size - 1)
    copy.deepcopy(pcd_np_cor)
    # 4. 合并坐标与标签
    pcd_np = np.concatenate([pcd_np_cor, pcd_label], axis=-1)

    # 5. 排序：按坐标排序，为 Numba 处理做准备
    # lexsort: 对多个键进行间接排序 (先按 z, 再 y, 再 x)
    # 255: noise, 1-16 normal classes, 0 unoccupied
    pcd_np = pcd_np[np.lexsort((pcd_np_cor[:, 0], pcd_np_cor[:, 1], pcd_np_cor[:, 2])), :]
    pcd_np = pcd_np.astype(np.int64)

    # 6. [核心] Numba 加速体素化
    # 初始化全 0 网格
    processed_label = np.ones(grid_size, dtype=np.uint8) * unoccupied
    # 将稀疏点填入稠密网格，处理冲突（同一个体素可能有多个点，投票决定）
    processed_label = nb_process_label(processed_label, pcd_np)
    # 清理噪声
    noise_mask = processed_label == 255
    processed_label[noise_mask] = 0
    return processed_label


def voxel2world(voxel, voxel_size=np.array([0.5, 0.5, 0.5]), pc_range=np.array([-50.0, -50.0, -5.0, 50.0, 50.0, 3.0])):
    """
    体素索引 -> 物理世界坐标
    voxel: [N, 3]
    """
    return voxel * voxel_size[None, :] + pc_range[:3][None, :]


def world2voxel(wolrd, voxel_size=np.array([0.5, 0.5, 0.5]), pc_range=np.array([-50.0, -50.0, -5.0, 50.0, 50.0, 3.0])):
    """
    物理世界坐标 -> 体素索引
    wolrd: [N, 3]
    """
    return (wolrd - pc_range[:3][None, :]) / voxel_size[None, :]


# u1: uint8, u8: uint16, i8: int64
@nb.jit("u1[:,:,:](u1[:,:,:],i8[:,:])", nopython=True, cache=True, parallel=False)
def nb_process_label(processed_label, sorted_label_voxel_pair):
    """
    原理：由于输入是稀疏点云，可能有多个点落在同一个体素内。
    这个函数统计每个体素内出现次数最多的标签（Voting/Majority Rule）。
    输入必须是按坐标排序过的，这样相同的体素点会连续出现。
    """
    label_size = 256
    counter = np.zeros((label_size,), dtype=np.uint16)
    counter[sorted_label_voxel_pair[0, 3]] = 1
    cur_sear_ind = sorted_label_voxel_pair[0, :3]
    for i in range(1, sorted_label_voxel_pair.shape[0]):
        cur_ind = sorted_label_voxel_pair[i, :3]
        # 如果当前点和上一个点坐标不同（换体素了）
        if not np.all(np.equal(cur_ind, cur_sear_ind)):
            # 结算上一个体素：取出现次数最多的标签
            processed_label[cur_sear_ind[0], cur_sear_ind[1], cur_sear_ind[2]] = np.argmax(counter)
            # 重置计数器
            counter = np.zeros((label_size,), dtype=np.uint16)
            cur_sear_ind = cur_ind
        # 计数增加
        counter[sorted_label_voxel_pair[i, 3]] += 1
    # 处理最后一个体素
    processed_label[cur_sear_ind[0], cur_sear_ind[1], cur_sear_ind[2]] = np.argmax(counter)

    return processed_label


def create_full_center_coords(shape=(200, 200, 16), x_range=(-50.0, 50.0), y_range=(-50.0, 50.0), z_range=(-5, 3)):
    """生成 3D 网格中心坐标 (Meshgrid)"""
    x = torch.linspace(x_range[0], x_range[1], shape[0]).view(-1, 1, 1).expand(shape)
    y = torch.linspace(y_range[0], y_range[1], shape[1]).view(1, -1, 1).expand(shape)
    z = torch.linspace(z_range[0], z_range[1], shape[2]).view(1, 1, -1).expand(shape)

    center_coords = torch.stack((x, y, z), dim=-1)

    return center_coords


if __name__ == "__main__":

    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument("--index_list", nargs="+", type=int, default=None)
    parser.add_argument("--dataset_path", type=str, default="./data/nuScenes/")
    parser.add_argument("--occ_path", type=str, default="./data/occ_data/")
    parser.add_argument("--layout_path", type=str, default="./data/layout/")
    parser.add_argument("--render_path", type=str, default="./data/occ_render_map/")
    parser.add_argument("--vis", action="store_true")

    args = parser.parse_args()

    # render train data
    # train_pkl_path = os.path.join(args.dataset_path, "nuscenes_advanced_12Hz_infos_val.pkl")
    train_pkl_path = "./data/nuscenes_mmdet3d-12Hz/nuscenes_mini_advanced_12Hz_infos_val.pkl"
    render_base_path = os.path.join(args.render_path, "val")
    # occ_base_path = os.path.join(args.occ_path, "val")
    occ_base_path = os.path.join(args.occ_path)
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

    for index in index_list:
        try:
            item = items_data[index]
            render_occ_semantic_map(
                item, render_base_path, occ_base_path=occ_base_path, layout_base_path=layout_base_path, is_vis=args.vis
            )

        except Exception as e:
            print(f"Error: {e}")
            with open("./error_list.txt", "a") as f:
                f.write(str(index) + "\n")
            continue

        with open("./success_list.txt", "a") as f:
            f.write(str(index) + "\n")


"""

python ./gs_render/render_eval_condition_gen.py \
    --dataset_path ./data/nuscenes-mmdet3d-12Hz \
    --occ_path ./data/GT_occupancy_mini_12Hz_800_800/dense_voxels_with_semantic \
    --layout_path ./data/bev_layout/12hz_800_800_mini \
    --render_path ./data/results/video/render_maps_gen_50 \
    --vis
"""
