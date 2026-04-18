import argparse
import os
import pickle

import numpy as np
from map_visualizer import visualize_map
from PIL import Image
from pyvirtualdisplay import Display
from tqdm import tqdm

display = Display(visible=False, size=(1280, 1024))
display.start()

from mayavi import mlab

mlab.options.offscreen = True


camera_names = ["CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT"]
colors = np.array(
    [
        [255, 120, 50, 255],  # barrier              orange
        [255, 192, 203, 255],  # bicycle              pink
        [255, 255, 0, 255],  # bus                  yellow
        [0, 150, 245, 255],  # car                  blue
        [0, 255, 255, 255],  # construction_vehicle cyan
        [255, 127, 0, 255],  # motorcycle           dark orange
        [255, 0, 0, 255],  # pedestrian           red
        [255, 240, 150, 255],  # traffic_cone         light yellow
        [135, 60, 0, 255],  # trailer              brown
        [160, 32, 240, 255],  # truck                purple
        [255, 0, 255, 255],  # driveable_surface    dark pink
        # [175,   0,  75, 255],       # other_flat           dark red
        [139, 137, 137, 255],
        [75, 0, 75, 255],  # sidewalk             dard purple
        [150, 240, 80, 255],  # terrain              light green
        [230, 230, 250, 255],  # manmade              white
        [0, 175, 0, 255],  # vegetation           green
        [251, 154, 153, 255],  # 17 ped_crossing
        [255, 200, 0, 255],  # 18 road_divider
        [130, 130, 130, 255],  # 19 lane_divider
        # [  0, 255, 127, 255],       # ego car              dark cyan
        # [255,  99,  71, 255],
        # [  0, 191, 255, 255]
    ]
).astype(np.uint8)


def get_grid_coords(dims, resolution):
    """
    :param dims: the dimensions of the grid [x, y, z] (i.e. [256, 256, 32])
    :return coords_grid: is the center coords of voxels in the grid
    """

    g_xx = np.arange(0, dims[0])  # [0, 1, ..., 256]
    # g_xx = g_xx[::-1]
    g_yy = np.arange(0, dims[1])  # [0, 1, ..., 256]
    # g_yy = g_yy[::-1]
    g_zz = np.arange(0, dims[2])  # [0, 1, ..., 32]

    # Obtaining the grid with coords...
    xx, yy, zz = np.meshgrid(g_xx, g_yy, g_zz)
    coords_grid = np.array([xx.flatten(), yy.flatten(), zz.flatten()]).T
    coords_grid = coords_grid.astype(np.float32)
    resolution = np.array(resolution, dtype=np.float32).reshape([1, 3])

    coords_grid = (coords_grid * resolution) + resolution / 2

    return coords_grid


def draw_nusc_occupancy_Bev_Front(
    voxels,
    vox_origin,
    voxel_size=0.2,
    grid=None,
    pred_lidarseg=None,
    target_lidarseg=None,
    save_folder=None,
    cat_save_file=None,
    cam_positions=None,
    focal_positions=None,
    bev_layout=None,
):
    w, h, z = voxels.shape
    grid = grid.astype(np.int32)

    # Compute the voxels coordinates
    grid_coords = get_grid_coords([voxels.shape[0], voxels.shape[1], voxels.shape[2]], voxel_size) + np.array(
        vox_origin, dtype=np.float32
    ).reshape([1, 3])
    grid_coords = np.vstack([grid_coords.T, voxels.reshape(-1)]).T

    grid_coords[grid_coords[:, 3] == 17, 3] = 20
    car_vox_range = np.array(
        [[w // 2 - 2 - 4, w // 2 - 2 + 4], [h // 2 - 2 - 4, h // 2 - 2 + 4], [z // 2 - 2 - 3, z // 2 - 2 + 3]],
        dtype=np.int32,
    )
    """Draw the colorful ego-vehicle."""

    # car_x = np.arange(car_vox_range[0, 0], car_vox_range[0, 1])
    # car_y = np.arange(car_vox_range[1, 0], car_vox_range[1, 1])
    # car_z = np.arange(car_vox_range[2, 0], car_vox_range[2, 1])
    # car_xx, car_yy, car_zz = np.meshgrid(car_x, car_y, car_z)
    # car_label = np.zeros([8, 8, 6], dtype=np.int32)
    # car_label[:3, :, :2] = 17
    # car_label[3:6, :, :2] = 18
    # car_label[6:, :, :2] = 19
    # car_label[:3, :, 2:4] = 18
    # car_label[3:6, :, 2:4] = 19
    # car_label[6:, :, 2:4] = 17
    # car_label[:3, :, 4:] = 19
    # car_label[3:6, :, 4:] = 17
    # car_label[6:, :, 4:] = 18
    # car_grid = np.array([car_xx.flatten(), car_yy.flatten(), car_zz.flatten()]).T
    # car_indexes = car_grid[:, 0] * h * z + car_grid[:, 1] * z + car_grid[:, 2]
    # grid_coords[car_indexes, 3] = car_label.flatten()

    # Get the voxels inside FOV
    fov_grid_coords = grid_coords

    # Remove empty and unknown voxels
    fov_voxels = fov_grid_coords[(fov_grid_coords[:, 3] > 0) & (fov_grid_coords[:, 3] < 20)]
    # print(len(fov_voxels))

    figure = mlab.figure(size=(2560, 1440), bgcolor=(1, 1, 1))
    # Draw occupied inside FOV voxels
    voxel_size = sum(voxel_size) / 3
    plt_plot_fov = mlab.points3d(
        fov_voxels[:, 0],
        fov_voxels[:, 1],
        fov_voxels[:, 2],
        fov_voxels[:, 3],
        colormap="viridis",
        scale_factor=voxel_size - 0.05 * voxel_size,
        mode="cube",
        opacity=1.0,
        vmin=1,
        vmax=19,  # 16
    )

    plt_plot_fov.glyph.scale_mode = "scale_by_vector"
    plt_plot_fov.module_manager.scalar_lut_manager.lut.table = colors
    scene = figure.scene

    os.makedirs(save_folder, exist_ok=True)
    # visualize_keys = ['CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT',
    # 		'CAM_BACK_LEFT', 'CAM_BACK', 'CAM_BACK_RIGHT', 'DRIVING_VIEW', 'BIRD_EYE_VIEW']
    visualize_keys = ["DRIVING_VIEW", "BIRD_EYE_VIEW", "VIEW_1"]

    for i in range(len(visualize_keys)):
        # from six cameras
        # if i < 6:
        # 	scene.camera.position = cam_positions[i] - np.array([0.7, 1.3, 0.])
        # 	scene.camera.focal_point = focal_positions[i] - np.array([0.7, 1.3, 0.])
        # 	scene.camera.view_angle = 35 if i != 3 else 60
        # 	scene.camera.view_up = [0.0, 0.0, 1.0]
        # 	scene.camera.clipping_range = [0.01, 300.]
        # 	scene.camera.compute_view_plane_normal()
        # 	scene.render()

        # bird-eye-view and facing front
        if i == 0:
            scene.camera.position = [0.75131739, -35.08337438, 16.71378558]
            scene.camera.focal_point = [0.75131739, -34.21734897, 16.21378558]
            scene.camera.view_angle = 40.0
            scene.camera.view_up = [0.0, 0.0, 1.0]
            scene.camera.clipping_range = [0.01, 300.0]
            scene.camera.compute_view_plane_normal()
            scene.render()

        # bird-eye-view
        elif i == 1:
            scene.camera.position = [0.75131739, 0.78265103, 93.21378558]
            scene.camera.focal_point = [0.75131739, 0.78265103, 92.21378558]
            scene.camera.view_angle = 48.0
            scene.camera.view_up = [0.0, 1.0, 0.0]
            scene.camera.clipping_range = [0.01, 400.0]
            scene.camera.compute_view_plane_normal()
            scene.render()
        else:
            scene.camera.position = [-70, -70, 60]
            scene.camera.focal_point = [0.008333206176757812, -0.008333206176757812, -3]
            scene.camera.view_angle = 40.0
            scene.camera.view_up = [0, 0, 1]
            scene.camera.clipping_range = [10, 222.91192666552377]
            scene.camera.compute_view_plane_normal()
            scene.render()
        save_file = os.path.join(save_folder, "{}.png".format(visualize_keys[i]))
        mlab.savefig(save_file)

    mlab.close()

    map_img_np = visualize_map(bev_layout)
    map_img = Image.fromarray(map_img_np)
    map_img.save(os.path.join(save_folder, "BEV_Layout.png"))

    # read rendered images, combine, and create the predictions
    cam_img_size = [480, 270]
    pred_img_size = [1920, 1080]
    spacing = 10

    cam_w, cam_h = cam_img_size
    pred_w, pred_h = pred_img_size
    result_w = cam_w * 6 + 5 * spacing + 1000 + spacing
    result_h = cam_h * 2 + pred_h + 2 * spacing

    # pred_imgs = []
    # for cam_name in camera_names:
    # 	pred_img_file = os.path.join(save_folder, '{}.png'.format(cam_name))
    # 	pred_img = Image.open(pred_img_file).resize(cam_img_size, Image.BILINEAR)
    # 	pred_imgs.append(pred_img)

    drive_view_occ = Image.open(os.path.join(save_folder, "DRIVING_VIEW.png")).resize(pred_img_size, Image.BILINEAR)
    bev_occ = (
        Image.open(os.path.join(save_folder, "BIRD_EYE_VIEW.png"))
        .resize(pred_img_size, Image.BILINEAR)
        .crop([460, 0, 1460, 1080])
    )
    bev_layout = Image.open(os.path.join(save_folder, "BEV_Layout.png")).resize([1000, 1080], Image.BILINEAR)
    # create the output image
    # result = Image.new(pred_imgs[0].mode, (result_w, result_h), (0, 0, 0))

    # result.paste(pred_imgs[0], box=(3*cam_w+3*spacing, 0))
    # result.paste(pred_imgs[1], box=(4*cam_w+4*spacing, 0))
    # result.paste(pred_imgs[2], box=(5*cam_w+5*spacing, 0))

    # result.paste(pred_imgs[3], box=(3*cam_w+3*spacing, 1*cam_h+1*spacing))
    # result.paste(pred_imgs[4], box=(4*cam_w+4*spacing, 1*cam_h+1*spacing))
    # result.paste(pred_imgs[5], box=(5*cam_w+5*spacing, 1*cam_h+1*spacing))

    result = Image.new(drive_view_occ.mode, (result_w, result_h), (0, 0, 0))
    result.paste(drive_view_occ, box=(0, 2 * cam_h + 2 * spacing))
    result.paste(bev_occ, box=(1 * pred_w + 1 * spacing, 2 * cam_h + 2 * spacing))
    result.paste(bev_layout, box=(1 * pred_w + 2 * spacing + 1000, 2 * cam_h + 2 * spacing))
    # result.save(cat_save_file)
    return result


# ============================================================================
# 渲染工具函数：用于 occ_sim_viewer.py
# ============================================================================

from typing import Dict, List, Optional, Tuple
import torch
from pyquaternion import Quaternion

# 确保 numpy 已导入（用于类型注解和默认值）
import numpy as np

# 相机顺序（与 occ_sim_viewer.py 保持一致）
CAMS = ["CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_RIGHT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_FRONT_LEFT"]
CAM_VIEW_ORDER = [5, 0, 1, 4, 3, 2]  # FL, F, FR / BL, B, BR

# 语义类别数（用于 gsplat 渲染）
SEM_CLASSES = 20

# 从 occ_gt_utils 导入常量
try:
    from occupancy_gen.occ_tools.occ_gt_utils import VOXEL_ORIGIN, VOXEL_SIZE, GRID_SIZE, EMPTY_LABEL_ID
except ImportError:
    # 如果导入失败，使用默认值
    VOXEL_ORIGIN = np.array([-40.0, -40.0, -1.0], dtype=np.float32)
    VOXEL_SIZE = np.array([0.4, 0.4, 0.4], dtype=np.float32)
    GRID_SIZE = np.array([200, 200, 16], dtype=np.int32)
    EMPTY_LABEL_ID = 0


def semantic_to_color(sem_id: np.ndarray) -> np.ndarray:
    """
    将语义 ID 转换为颜色（RGB，0-255）。
    使用 visualize_nuscenes_occupancy.py 中的 colors 数组。
    
    Args:
        sem_id: 语义 ID 数组，shape [H, W] 或 [N]
        
    Returns:
        RGB 颜色数组，shape [H, W, 3] 或 [N, 3]
    """
    sem_id = np.asarray(sem_id, dtype=np.int64)
    original_shape = sem_id.shape
    sem_id_flat = sem_id.flatten()
    
    # 映射到 colors 数组的索引（colors 有 20 个条目，对应 0-19）
    sem_id_clipped = np.clip(sem_id_flat, 0, len(colors) - 1)
    
    # 提取 RGB（去掉 alpha 通道）
    rgb_flat = colors[sem_id_clipped, :3]
    
    # 恢复原始形状
    if len(original_shape) == 2:
        return rgb_flat.reshape(original_shape[0], original_shape[1], 3)
    else:
        return rgb_flat.reshape(original_shape[0], 3)


def depth_to_color(depth: np.ndarray, vmin: Optional[float] = None, vmax: Optional[float] = None) -> np.ndarray:
    """
    将深度值转换为颜色（RGB，0-255）。
    
    Args:
        depth: 深度数组，shape [H, W]
        vmin: 最小深度值（可选）
        vmax: 最大深度值（可选）
        
    Returns:
        RGB 颜色数组，shape [H, W, 3]
    """
    x = depth.astype(np.float32)
    if x.size == 0:
        return np.zeros((0, 0, 3), dtype=np.uint8)
    if vmin is None:
        vmin = float(np.min(x))
    if vmax is None:
        vmax = float(np.max(x))
    x = (x - vmin) / (vmax - vmin + 1e-8)
    x = 1.0 - np.clip(x, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * x - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * x - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * x - 1.0), 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1)
    return (rgb * 255.0).astype(np.uint8)


def create_full_center_coords(
    shape: Tuple[int, int, int], 
    x_range: Tuple[float, float], 
    y_range: Tuple[float, float], 
    z_range: Tuple[float, float]
) -> torch.Tensor:
    """
    生成规则体素网格的中心坐标。
    输出 tensor 形状为 (W, H, D, 3) -> view 后为 (N, 3)
    """
    # 确保 shape 是 tuple
    if isinstance(shape, np.ndarray):
        shape = tuple(shape.tolist())
    elif not isinstance(shape, tuple):
        shape = tuple(shape)
    
    x = torch.linspace(x_range[0], x_range[1], shape[0]).view(-1, 1, 1).expand(shape)
    y = torch.linspace(y_range[0], y_range[1], shape[1]).view(1, -1, 1).expand(shape)
    z = torch.linspace(z_range[0], z_range[1], shape[2]).view(1, 1, -1).expand(shape)
    center_coords = torch.stack((x, y, z), dim=-1)
    return center_coords


def prepare_gaussians_from_voxel_grid(
    semantics: np.ndarray,
    voxel_origin: np.ndarray = None,
    voxel_size: np.ndarray = None,
    grid_size: np.ndarray = None,
    empty_label_id: int = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    从语义体素网格生成高斯属性（用于 gsplat 渲染）。
    
    Args:
        semantics: 语义体素网格 (X, Y, Z)，值为 0-17 的标签
        voxel_origin: 体素原点坐标，默认使用 VOXEL_ORIGIN
        voxel_size: 体素大小，默认使用 VOXEL_SIZE
        grid_size: 网格大小，默认使用 GRID_SIZE
        empty_label_id: 空标签 ID，默认使用 EMPTY_LABEL_ID
        
    Returns:
        xyz, rgb, feat, rot, scale, opacity (只包含非空体素)
    """
    if voxel_origin is None:
        voxel_origin = VOXEL_ORIGIN
    if voxel_size is None:
        voxel_size = VOXEL_SIZE
    if grid_size is None:
        grid_size = GRID_SIZE
    if empty_label_id is None:
        empty_label_id = EMPTY_LABEL_ID
    
    device = torch.device("cuda")
    
    # 1. 生成规则网格坐标
    x_range = (float(voxel_origin[0]), float(voxel_origin[0] + voxel_size[0] * grid_size[0]))
    y_range = (float(voxel_origin[1]), float(voxel_origin[1] + voxel_size[1] * grid_size[1]))
    z_range = (float(voxel_origin[2]), float(voxel_origin[2] + voxel_size[2] * grid_size[2]))
    
    xyz = create_full_center_coords(tuple(grid_size), x_range, y_range, z_range).view(-1, 3).cuda().float()
    
    # 2. 展平语义标签并提取非空体素
    semantics_t = torch.from_numpy(semantics.astype(np.int64)).cuda()
    semantics_flat = semantics_t.view(-1, 1)  # (X*Y*Z, 1)
    occ_mask = semantics_flat[:, 0] != empty_label_id
    
    # 3. 准备语义特征 (one-hot encoding)
    semantics_gt = semantics_flat.permute(1, 0)  # (1, X*Y*Z)
    opacity = (semantics_gt.clone() != empty_label_id).float()
    opacity = opacity.permute(1, 0).cuda()  # (X*Y*Z, 1)
    
    # 将标签映射到 0-19 范围
    labels_clipped = semantics_flat.clone()
    labels_clipped[labels_clipped == empty_label_id] = 0
    labels_clipped = torch.clamp(labels_clipped, 0, SEM_CLASSES - 1)
    
    # One-hot encoding
    feat = torch.zeros((SEM_CLASSES, semantics_flat.shape[0]), device=device, dtype=torch.float32)
    for i in range(SEM_CLASSES):
        feat[i] = (labels_clipped.squeeze() == i).float()
    feat = feat.permute(1, 0)  # (X*Y*Z, SEM_CLASSES)
    
    # 4. 其他属性
    rgb = torch.zeros((semantics_flat.shape[0], 3), device=device, dtype=torch.float32)
    rot = torch.zeros((semantics_flat.shape[0], 4), device=device, dtype=torch.float32)
    rot[:, 0] = 1.0  # 单位四元数 [w, x, y, z] = [1, 0, 0, 0]
    scale = torch.ones((semantics_flat.shape[0], 3), device=device, dtype=torch.float32) * 0.2
    
    # 5. 只返回非空体素
    return (
        xyz[occ_mask],
        rgb[occ_mask],
        feat[occ_mask],
        rot[occ_mask],
        scale[occ_mask],
        opacity[occ_mask],
    )


def project_points_to_image(
    pts_ego: np.ndarray,
    labels: np.ndarray,
    cam_info: Dict,
    image_shape: Tuple[int, int],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    将点云投影到图像平面（用于投影渲染）。
    
    Args:
        pts_ego: 点云坐标 (N, 3)，自车坐标系
        labels: 点云标签 (N,)
        cam_info: 相机信息字典
        image_shape: 目标图像尺寸 (H, W)
        
    Returns:
        sem: 语义图 (H, W)
        depth: 深度图 (H, W)
    """
    target_h, target_w = image_shape
    if "cam_intrinsic" in cam_info:
        intrinsic_matrix = cam_info["cam_intrinsic"]
    elif "camera_intrinsics" in cam_info:
        intrinsic_matrix = cam_info["camera_intrinsics"]
    else:
        raise KeyError(f"Camera intrinsics not found in cam_info keys={list(cam_info.keys())}")

    K = np.eye(3, dtype=np.float32)
    K[:3, :3] = intrinsic_matrix

    src_w = cam_info.get("width", 1600)
    src_h = cam_info.get("height", 900)
    scale_x = float(target_w) / float(src_w)
    scale_y = float(target_h) / float(src_h)
    K[0, 0] = K[0, 0] * scale_x
    K[1, 1] = K[1, 1] * scale_y
    K[0, 2] = K[0, 2] * scale_x
    K[1, 2] = K[1, 2] * scale_y

    c2e = Quaternion(cam_info["sensor2ego_rotation"]).transformation_matrix
    c2e[:3, 3] = np.array(cam_info["sensor2ego_translation"])
    e2c = np.linalg.inv(c2e).astype(np.float32)

    pts_h = np.concatenate([pts_ego, np.ones((pts_ego.shape[0], 1), dtype=np.float32)], axis=1)
    pts_cam = (e2c @ pts_h.T).T[:, :3]

    z = pts_cam[:, 2]
    valid = z > 0.1
    pts_cam = pts_cam[valid]
    labels = labels[valid]
    z = z[valid]

    pix = (K @ pts_cam.T).T
    pix = pix[:, :2] / pix[:, 2:3]
    pix = np.round(pix).astype(np.int32)

    valid_pix = (
        (pix[:, 0] >= 0) & (pix[:, 0] < target_w) &
        (pix[:, 1] >= 0) & (pix[:, 1] < target_h)
    )
    pix = pix[valid_pix]
    z = z[valid_pix]
    labels = labels[valid_pix]

    pix_flat = pix[:, 1] * target_w + pix[:, 0]
    _, first = np.unique(pix_flat, return_index=True)
    pix_flat = pix_flat[first]
    pix = pix[first]
    z = z[first]
    labels = labels[first]

    depth = np.full((target_h * target_w,), 51.2, dtype=np.float32)
    sem = np.zeros((target_h * target_w,), dtype=np.int64)
    depth[pix_flat] = z
    sem[pix_flat] = labels
    return sem.reshape(target_h, target_w), depth.reshape(target_h, target_w)


def load_occ_layout(layout_path: str) -> np.ndarray:
    """
    加载 BEV Layout 数据 (.npz 格式)
    
    兼容两种保存格式：
    1. 命名保存：np.savez(path, bev_map=data) → 键名为 "bev_map"
    2. 未命名保存：np.savez(path, data) → 键名为 "arr_0"（默认）
    
    按顺序尝试：先查找 "bev_map"，再查找 "arr_0"
    """
    layout_file = np.load(open(layout_path, "rb"), encoding="bytes", allow_pickle=True)
    
    # 优先使用命名键 "bev_map"（新格式）
    if "bev_map" in layout_file:
        layout = layout_file["bev_map"]
    # 兼容未命名保存格式 "arr_0"（旧格式）
    elif "arr_0" in layout_file:
        layout = layout_file["arr_0"]
    else:
        # 如果都不存在，尝试获取第一个键（兜底方案）
        keys = list(layout_file.keys())
        if len(keys) > 0:
            layout = layout_file[keys[0]]
        else:
            raise ValueError(f"No valid data found in {layout_path}")
    
    return layout


def replace_occ_grid_with_bev(
    input_occ: np.ndarray,
    bevlayout: np.ndarray,
    driva_area_idx: int = 11,
    bev_replace_idx: List[int] = None,
    occ_replace_new_idx: List[int] = None,
) -> np.ndarray:
    """
    将 BEV 地图的精细语义融合到 3D 占据栅格中。
    
    参数:
        input_occ: 输入的 3D 占据栅格 (H, W, Z)
        bevlayout: BEV 语义地图 (C, H, W)
        driva_area_idx: 可行驶区域的索引（默认 11）
        bev_replace_idx: BEV 中要替换的图层索引（默认 [1, 5, 6]）
        occ_replace_new_idx: 替换后的新语义索引（默认 [17, 18, 19]）
    
    返回:
        融合后的 3D 占据栅格
    """
    import cv2
    
    if bev_replace_idx is None:
        bev_replace_idx = [1, 5, 6]  # ped_crossing, road_divider, lane_divider
    if occ_replace_new_idx is None:
        occ_replace_new_idx = [17, 18, 19]  # ped_crossing, road_divider, lane_divider
    
    # 1. 提取 BEV 中的特定图层
    roal_divider_mask = bevlayout[5, :, :].astype(np.uint8)
    lane_divider_mask = bevlayout[6, :, :].astype(np.uint8)
    
    # 2. 形态学腐蚀 (Erosion)
    roal_divider_mask = cv2.erode(roal_divider_mask, np.ones((2, 2), np.uint8))
    lane_divider_mask = cv2.erode(lane_divider_mask, np.ones((2, 2), np.uint8))
    
    # 更新掩码
    bevlayout[5, :, :] = roal_divider_mask.astype(bool)
    bevlayout[6, :, :] = lane_divider_mask.astype(bool)
    
    n = len(bev_replace_idx)
    x_max, y_max = input_occ.shape[0], input_occ.shape[1]
    output_occ = input_occ.copy()
    
    # 准备替换掩码列表
    bev_replace_mask = []
    for i in range(n):
        bev_replace_mask.append(bevlayout[bev_replace_idx[i]] == 1)
    
    # 3. 逐柱 (Column-wise) 替换
    for x in range(x_max):
        for y in range(y_max):
            for i in range(n):
                if bev_replace_mask[i][x, y]:
                    occupancy_data = input_occ[x, y, :]
                    # 检查 Z 轴上是否有 "可行驶区域"
                    if driva_area_idx in occupancy_data:
                        max_11_index = np.where(occupancy_data == driva_area_idx)
                        output_occ[x, y, max_11_index] = occ_replace_new_idx[i]
    return output_occ


def apply_semantic_colormap_gsplat(semantic: np.ndarray) -> np.ndarray:
    """
    使用 render_utils.py 中的颜色映射将语义 ID 转换为颜色（RGB，0-255）。
    不影响 visualize_nuscenes_occupancy.py 原有的颜色映射。
    
    Args:
        semantic: 语义图，numpy/torch tensor，shape (H, W) 或 (N, H, W)
        
    Returns:
        RGB 颜色数组，shape (H, W, 3)，值范围 0-255，dtype uint8
    """
    import torch
    
    # 颜色映射表（与 render_utils.py 中的一致）
    color_id = np.zeros((20, 3), dtype=np.uint8)
    color_id[0, :] = [255, 120, 50]
    color_id[1, :] = [255, 192, 203]
    color_id[2, :] = [255, 255, 0]
    color_id[3, :] = [0, 150, 245]
    color_id[4, :] = [0, 255, 255]
    color_id[5, :] = [255, 127, 0]
    color_id[6, :] = [255, 0, 0]
    color_id[7, :] = [255, 240, 150]
    color_id[8, :] = [135, 60, 0]
    color_id[9, :] = [160, 32, 240]
    color_id[10, :] = [255, 0, 255]
    color_id[11, :] = [139, 137, 137]
    color_id[12, :] = [75, 0, 75]
    color_id[13, :] = [150, 240, 80]
    color_id[14, :] = [230, 230, 250]
    color_id[15, :] = [0, 175, 0]
    color_id[16, :] = [0, 255, 127]
    color_id[17, :] = [222, 155, 161]
    color_id[18, :] = [140, 62, 69]
    color_id[19, :] = [227, 164, 30]
    
    # 转换为 numpy array
    if torch.is_tensor(semantic):
        semantic_np = semantic.detach().cpu().numpy()
    else:
        semantic_np = np.asarray(semantic)
    
    # 处理多通道语义图（one-hot encoding）
    if semantic_np.ndim == 3:
        # (N, H, W) -> (H, W)
        semantic_np = np.argmax(semantic_np, axis=0)
    elif semantic_np.ndim == 4:
        # (1, N, H, W) -> (H, W)
        semantic_np = np.argmax(semantic_np.squeeze(), axis=0)
    
    semantic_np = semantic_np.squeeze()
    assert semantic_np.ndim == 2, f"Expected 2D semantic map, got shape {semantic_np.shape}"
    
    # 映射到颜色
    h, w = semantic_np.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    for i in range(20):
        mask = semantic_np == i
        rgb[mask, 0] = color_id[i, 0]
        rgb[mask, 1] = color_id[i, 1]
        rgb[mask, 2] = color_id[i, 2]
    
    return rgb


def apply_depth_colormap_gsplat(depth: np.ndarray, minmax: Optional[Tuple[float, float]] = None, cmap: int = None) -> np.ndarray:
    """
    使用 render_utils.py 中的深度颜色映射将深度值转换为颜色（RGB，0-255）。
    不影响 visualize_nuscenes_occupancy.py 原有的深度颜色映射。
    
    Args:
        depth: 深度图，numpy/torch tensor，shape (H, W) 或 (1, H, W)
        minmax: 最小和最大深度值（可选）
        cmap: OpenCV 颜色映射类型（默认 cv2.COLORMAP_JET）
        
    Returns:
        RGB 颜色数组，shape (H, W, 3)，值范围 0-255，dtype uint8
    """
    import cv2
    import torch
    
    # 转换为 numpy array
    if torch.is_tensor(depth):
        gray = depth.detach().cpu().numpy().astype(np.float32)
    else:
        gray = np.asarray(depth, dtype=np.float32)
    
    gray = gray.squeeze()
    assert gray.ndim == 2, f"Expected 2D depth map, got shape {gray.shape}"
    
    # 处理 NaN 值
    x = np.nan_to_num(gray)
    
    # 归一化
    if minmax is None:
        mi = np.min(x)
        ma = np.max(x)
    else:
        mi, ma = minmax
    x = (x - mi) / (ma - mi + 1e-8)
    
    # 反转颜色映射（与 render_utils.py 一致）
    x = 1 - x
    x = (255 * x).astype(np.uint8)
    
    # 应用 OpenCV 颜色映射
    if cmap is None:
        cmap = cv2.COLORMAP_JET
    x_colored = cv2.applyColorMap(x, cmap)
    
    # 转换为 RGB（OpenCV 使用 BGR）
    rgb = cv2.cvtColor(x_colored, cv2.COLOR_BGR2RGB)
    
    return rgb


def render_semantic_depth_cams_gsplat(
    cam_infos: Dict,
    image_shape: Tuple[int, int],
    semantics: Optional[np.ndarray] = None,
    pts_ego: Optional[np.ndarray] = None,
    labels: Optional[np.ndarray] = None,
    voxel_origin: np.ndarray = None,
    voxel_size: np.ndarray = None,
    grid_size: np.ndarray = None,
    empty_label_id: int = None,
    bev_layout: Optional[np.ndarray] = None,
    use_gsplat_colormap: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    使用 gsplat 渲染多个相机视角的语义图和深度图。
    
    Args:
        cam_infos: 相机信息字典
        image_shape: 目标图像尺寸 (H, W)
        semantics: 语义体素网格 (X, Y, Z)，优先使用
        pts_ego: 点云坐标（向后兼容，如果 semantics 为 None 则使用）
        labels: 点云标签（向后兼容，如果 semantics 为 None 则使用）
        voxel_origin: 体素原点坐标
        voxel_size: 体素大小
        grid_size: 网格大小
        empty_label_id: 空标签 ID
        bev_layout: BEV 语义地图 (C, H, W)，用于增强语义（可选）
        use_gsplat_colormap: 是否使用 render_utils.py 中的颜色映射（默认 False，使用原有颜色）
        
    Returns:
        sem_grid: 语义图网格 (拼接后的图像)
        dep_grid: 深度图网格 (拼接后的图像)
    """
    from video_gen.gs_render.gaussian_model.gaussian_renderer import render_semantic_depth
    
    # BEV 增强：如果提供了 BEV layout，则融合到语义网格中
    if semantics is not None and bev_layout is not None:
        # 旋转 BEV layout 以对齐坐标系（与 render_eval_condition_gussian.py 一致）
        bev_layout_rotated = torch.from_numpy(bev_layout.astype(np.float64))
        bev_layout_rotated = torch.rot90(bev_layout_rotated, k=3, dims=(1, 2))
        bev_layout_rotated = bev_layout_rotated.numpy()
        
        # 应用 BEV 增强
        semantics = replace_occ_grid_with_bev(semantics, bev_layout_rotated)
    
    # 优先使用语义网格
    if semantics is not None:
        xyz, rgb, feat, rot, scale, opacity = prepare_gaussians_from_voxel_grid(
            semantics, voxel_origin, voxel_size, grid_size, empty_label_id
        )
    elif pts_ego is not None and labels is not None:
        # 从点云生成高斯（简化版本）
        device = torch.device("cuda")
        xyz = torch.from_numpy(pts_ego).to(device=device, dtype=torch.float32)
        labels_t = torch.from_numpy(labels).to(device=device, dtype=torch.long)
        feat = torch.zeros((xyz.shape[0], SEM_CLASSES), device=device, dtype=torch.float32)
        feat[torch.arange(xyz.shape[0], device=device), labels_t] = 1.0
        rgb = torch.zeros((xyz.shape[0], 3), device=device, dtype=torch.float32)
        rot = torch.zeros((xyz.shape[0], 4), device=device, dtype=torch.float32)
        rot[:, 0] = 1.0  # 单位四元数 [w, x, y, z] = [1, 0, 0, 0]
        scale = torch.ones((xyz.shape[0], 3), device=device, dtype=torch.float32) * 0.2
        opacity = torch.ones((xyz.shape[0], 1), device=device, dtype=torch.float32)
    else:
        raise ValueError("Either semantics or (pts_ego, labels) must be provided")
    
    if xyz.shape[0] == 0:
        h, w = image_shape
        blank = np.zeros((h, w, 3), dtype=np.uint8)
        row = np.concatenate([blank, blank, blank], axis=1)
        sem_grid = np.concatenate([row, row], axis=0)
        dep_grid = np.concatenate([row, row], axis=0)
        return sem_grid, dep_grid

    sem_images: List[np.ndarray] = []
    depth_images: List[np.ndarray] = []

    for cam in CAMS:
        cam_info = cam_infos[cam]
        if "cam_intrinsic" in cam_info:
            intrinsic_matrix = cam_info["cam_intrinsic"]
        elif "camera_intrinsics" in cam_info:
            intrinsic_matrix = cam_info["camera_intrinsics"]
        else:
            raise KeyError(f"Camera intrinsics not found in cam_info keys={list(cam_info.keys())}")

        K = np.eye(3, dtype=np.float32)
        K[:3, :3] = intrinsic_matrix
        K = torch.from_numpy(K).cuda().float()

        c2e = Quaternion(cam_info["sensor2ego_rotation"]).transformation_matrix
        c2e[:3, 3] = np.array(cam_info["sensor2ego_translation"])
        c2e = torch.from_numpy(c2e).cuda().float()

        target_h, target_w = image_shape
        src_w = cam_info.get("width", 1600)
        src_h = cam_info.get("height", 900)
        scale_x = float(target_w) / float(src_w)
        scale_y = float(target_h) / float(src_h)
        K[0, 0] = K[0, 0] * scale_x
        K[1, 1] = K[1, 1] * scale_y
        K[0, 2] = K[0, 2] * scale_x
        K[1, 2] = K[1, 2] * scale_y

        render_pkg = render_semantic_depth(
            c2e,
            K,
            image_shape,
            xyz,
            rgb,
            feat,
            rot,
            scale,
            opacity,
            bg_color=[0, 0, 0],
        )

        sem_feat = render_pkg["render_feat"]
        if sem_feat.shape[0] != 1:
            sem_id = torch.max(sem_feat, dim=0)[1].squeeze().cpu().numpy()
        else:
            sem_id = sem_feat.squeeze().cpu().numpy()
        
        # 根据 use_gsplat_colormap 选择颜色映射
        if use_gsplat_colormap:
            sem_images.append(apply_semantic_colormap_gsplat(sem_id))
        else:
            sem_images.append(semantic_to_color(sem_id))

        dep = render_pkg["render_depth"][0].detach().cpu().numpy()
        # 根据 use_gsplat_colormap 选择深度颜色映射
        if use_gsplat_colormap:
            # 限制深度范围（与 render_eval_condition_gussian.py 一致）
            dep_clamped = np.clip(dep, 0.1, 40.0)
            depth_images.append(apply_depth_colormap_gsplat(dep_clamped))
        else:
            depth_images.append(depth_to_color(dep))

    sem_images = [sem_images[i] for i in CAM_VIEW_ORDER]
    depth_images = [depth_images[i] for i in CAM_VIEW_ORDER]

    row1 = np.concatenate(sem_images[:3], axis=1)
    row2 = np.concatenate(sem_images[3:], axis=1)
    sem_grid = np.concatenate([row1, row2], axis=0)

    row3 = np.concatenate(depth_images[:3], axis=1)
    row4 = np.concatenate(depth_images[3:], axis=1)
    dep_grid = np.concatenate([row3, row4], axis=0)

    return sem_grid, dep_grid


def render_semantic_depth_cams_proj(
    cam_infos: Dict,
    image_shape: Tuple[int, int],
    pts_ego: np.ndarray,
    labels: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    使用投影方法渲染多个相机视角的语义图和深度图。
    
    Args:
        cam_infos: 相机信息字典
        image_shape: 目标图像尺寸 (H, W)
        pts_ego: 点云坐标 (N, 3)
        labels: 点云标签 (N,)
        
    Returns:
        sem_grid: 语义图网格 (拼接后的图像)
        dep_grid: 深度图网格 (拼接后的图像)
    """
    sem_images: List[np.ndarray] = []
    depth_images: List[np.ndarray] = []

    for cam in CAMS:
        sem, depth = project_points_to_image(pts_ego, labels, cam_infos[cam], image_shape)
        sem_images.append(semantic_to_color(sem))
        depth_images.append(depth_to_color(depth))

    sem_images = [sem_images[i] for i in CAM_VIEW_ORDER]
    depth_images = [depth_images[i] for i in CAM_VIEW_ORDER]

    row1 = np.concatenate(sem_images[:3], axis=1)
    row2 = np.concatenate(sem_images[3:], axis=1)
    sem_grid = np.concatenate([row1, row2], axis=0)

    row3 = np.concatenate(depth_images[:3], axis=1)
    row4 = np.concatenate(depth_images[3:], axis=1)
    dep_grid = np.concatenate([row3, row4], axis=0)

    return sem_grid, dep_grid


class MayaviOccRenderer:
    """
    Mayavi 体素渲染器（用于渲染体素视角）。
    """
    def __init__(
        self,
        image_size: Tuple[int, int],
        bg_black: bool = False,
        view_angle: float = 35.0,
        focal: float = 0.0055,
        opacity: float = 1.0,
        voxel_origin: np.ndarray = None,
        voxel_size: np.ndarray = None,
        grid_size: np.ndarray = None,
        empty_label_id: int = None,
    ) -> None:
        """
        初始化 Mayavi 渲染器。
        
        Args:
            image_size: 图像尺寸 (H, W)
            bg_black: 是否使用黑色背景
            view_angle: 视场角（度）
            focal: 焦距参数（用于计算 focal_point）
            opacity: 不透明度
            voxel_origin: 体素原点坐标
            voxel_size: 体素大小
            grid_size: 网格大小
            empty_label_id: 空标签 ID
        """
        from mayavi import mlab
        mlab.options.offscreen = True
        self._mlab = mlab
        self._h, self._w = image_size
        self._view_angle = float(view_angle)
        self._focal = float(focal)
        self._opacity = float(opacity)
        
        if voxel_origin is None:
            voxel_origin = VOXEL_ORIGIN
        if voxel_size is None:
            voxel_size = VOXEL_SIZE
        if grid_size is None:
            grid_size = GRID_SIZE
        if empty_label_id is None:
            empty_label_id = EMPTY_LABEL_ID
        
        self._voxel_origin = voxel_origin
        self._voxel_size = voxel_size
        self._grid_size = grid_size
        self._empty_label_id = empty_label_id

        bgcolor = (0.0, 0.0, 0.0) if bg_black else (1.0, 1.0, 1.0)
        self._fig = mlab.figure(size=(self._w, self._h), bgcolor=bgcolor)

        self._plot = None
        self._n_points = 0
        
        # 构建颜色查找表（RGBA，0-255）
        # 确保颜色表有足够的条目（至少 20 个，对应 vmax=19）
        num_colors = max(len(colors), 20)
        if len(colors) < num_colors:
            # 如果颜色表不够，用最后一个颜色填充
            extended_colors = np.zeros((num_colors, 4), dtype=np.uint8)
            extended_colors[:len(colors)] = colors
            extended_colors[len(colors):] = colors[-1] if len(colors) > 0 else [0, 0, 0, 255]
            self._lut = extended_colors
        else:
            self._lut = colors[:num_colors].copy()
        
        self._rebuild_plot(np.zeros((1, 3), dtype=np.float32), np.zeros((1,), dtype=np.float32))

    def _rebuild_plot(self, points: np.ndarray, labels: np.ndarray) -> None:
        """重建 Mayavi 点云图。"""
        if self._plot is not None:
            try:
                self._plot.remove()
            except Exception:
                pass
        
        voxel_size_val = float(self._voxel_size[0])
        scale_factor = voxel_size_val - 0.05 * voxel_size_val
        
        self._plot = self._mlab.points3d(
            points[:, 0],
            points[:, 1],
            points[:, 2],
            labels,
            colormap="viridis",
            scale_factor=scale_factor,
            mode="cube",
            opacity=self._opacity,
            vmin=1,  # 参考 draw_nusc_occupancy_Bev_Front: vmin=1
            vmax=19,  # 参考 draw_nusc_occupancy_Bev_Front: vmax=19
        )
        
        self._plot.module_manager.scalar_lut_manager.lut.table = self._lut.astype(np.uint8)
        self._plot.glyph.scale_mode = "scale_by_vector"
        self._n_points = int(points.shape[0])

    def update_points(self, points: np.ndarray, labels: np.ndarray) -> None:
        """更新点云数据。"""
        points = np.asarray(points, dtype=np.float32)
        labels = np.asarray(labels, dtype=np.float32).reshape(-1)
        if points.shape[0] == 0:
            points = np.zeros((1, 3), dtype=np.float32)
            labels = np.zeros((1,), dtype=np.float32)
        if labels.shape[0] != points.shape[0]:
            n = min(labels.shape[0], points.shape[0])
            points = points[:n]
            labels = labels[:n]
        # 映射标签到 1-19 范围（参考 draw_nusc_occupancy_Bev_Front: vmin=1, vmax=19）
        labels = np.clip(labels, 1, 19).astype(np.float32)

        if self._plot is None or points.shape[0] != self._n_points:
            self._rebuild_plot(points, labels)
            return
        try:
            self._plot.mlab_source.set(
                x=points[:, 0],
                y=points[:, 1],
                z=points[:, 2],
                scalars=labels,
            )
        except Exception:
            self._rebuild_plot(points, labels)
    
    def update_from_semantics(self, semantics: np.ndarray) -> None:
        """
        从语义体素网格更新点云。
        
        Args:
            semantics: 语义体素网格 (X, Y, Z)，值为 0-17 的标签
        """
        from occupancy_gen.occ_tools.occ_gt_utils import voxel_indices_to_ego_points
        
        semantics = np.asarray(semantics, dtype=np.int64)
        
        if semantics.shape != tuple(self._grid_size):
            raise ValueError(
                f"semantics shape {semantics.shape} != expected {tuple(self._grid_size)}"
            )
        
        # 从语义网格提取非空体素
        occ_mask = semantics != self._empty_label_id
        ix, iy, iz = np.nonzero(occ_mask)
        
        if ix.size == 0:
            self.update_points(np.zeros((1, 3), dtype=np.float32), np.zeros((1,), dtype=np.float32))
            return
        
        # 提取标签
        labels = semantics[ix, iy, iz].astype(np.int64)
        
        # 将体素索引转换为 ego 坐标
        indices = np.stack([ix, iy, iz], axis=1)
        points = voxel_indices_to_ego_points(indices)
        
        # 映射标签到 1-19 范围（参考 draw_nusc_occupancy_Bev_Front）
        labels_for_mlab = labels.copy().astype(np.float32)
        labels_for_mlab[labels_for_mlab == self._empty_label_id] = 1  # 空标签映射到 1
        labels_for_mlab = np.clip(labels_for_mlab, 1, 19)
        
        self.update_points(points, labels_for_mlab)

    def render_views(self, cam_infos: Dict) -> np.ndarray:
        """
        渲染多个相机视角。
        
        Args:
            cam_infos: 相机信息字典
            
        Returns:
            拼接后的图像 (H, W, 3)
        """
        imgs: List[np.ndarray] = []
        scene = self._fig.scene
        ordered_cams = [CAMS[i] for i in CAM_VIEW_ORDER]
        
        # 计算相机位置和焦点位置
        cam_positions = []
        focal_positions = []
        f = self._focal
        
        for cam in ordered_cams:
            cam_info = cam_infos[cam]
            c2e = Quaternion(cam_info["sensor2ego_rotation"]).transformation_matrix
            c2e[:3, 3] = np.array(cam_info["sensor2ego_translation"])
            
            cam_position = (c2e @ np.array([0.0, 0.0, 0.0, 1.0]).reshape([4, 1])).flatten()[:3]
            cam_positions.append(cam_position)
            
            focal_position = (c2e @ np.array([0.0, 0.0, f, 1.0]).reshape([4, 1])).flatten()[:3]
            focal_positions.append(focal_position)
        
        # 渲染每个相机视角
        for i, cam in enumerate(ordered_cams):
            cam_position = cam_positions[i]
            focal_position = focal_positions[i]
            
            scene.camera.position = cam_position.tolist()
            scene.camera.focal_point = focal_position.tolist()
            scene.camera.view_angle = 35.0 if i != 3 else 60.0
            scene.camera.view_up = [0.0, 0.0, 1.0]
            scene.camera.clipping_range = [0.01, 300.0]
            scene.camera.compute_view_plane_normal()
            scene.render()

            img = self._mlab.screenshot(figure=self._fig, mode="rgb")
            if img.dtype != np.uint8:
                img = (img * 255).astype(np.uint8)
            imgs.append(img)

        row1 = np.concatenate(imgs[:3], axis=1)
        row2 = np.concatenate(imgs[3:], axis=1)
        return np.concatenate([row1, row2], axis=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="")
    parser.add_argument("--input_dir", default="./")
    parser.add_argument("--save_path", default="outputs")
    args = parser.parse_args()

    point_cloud_range = [-51.2, -51.2, -5.0, 51.2, 51.2, 3.0]
    occ_size = [256, 256, 32]
    voxel_x = (point_cloud_range[3] - point_cloud_range[0]) / occ_size[0]
    voxel_y = (point_cloud_range[4] - point_cloud_range[1]) / occ_size[1]
    voxel_z = (point_cloud_range[5] - point_cloud_range[2]) / occ_size[2]
    voxel_size = [voxel_x, voxel_y, voxel_z]

    # noqa
    constant_f = 0.0055
    sample_files = os.listdir(args.input_dir)
    save_path = args.save_path

    for index, sample_file in tqdm(enumerate(sample_files), total=len(sample_files)):
        if not sample_file[-3:] == "pkl":
            continue

        sample_token = sample_file.split(".")[0]
        sample_file = os.path.join(args.input_dir, sample_file)

        save_folder = os.path.join(save_path, "{}_assets".format(sample_token))
        cat_save_file = os.path.join(save_path, "{}_cat_vis.png".format(sample_token))

        if os.path.exists(cat_save_file):
            continue

        with open(sample_file, "rb") as f:
            sample_data = pickle.load(f)

        pred_voxels = sample_data["pred_voxels"]
        cam2lidar = sample_data["cam2lidar"]
        cam_positions = cam2lidar @ np.array([0.0, 0.0, 0.0, 1.0])
        cam_positions = cam_positions[:, :3]
        focal_positions = cam2lidar @ np.array([0.0, 0.0, constant_f, 1.0])
        focal_positions = focal_positions[:, :3]

        draw_nusc_occupancy_Bev_Front(
            voxels=pred_voxels,
            vox_origin=np.array(point_cloud_range[:3]),
            voxel_size=np.array(voxel_size),
            grid=np.array(occ_size),
            pred_lidarseg=None,
            target_lidarseg=None,
            save_folder=save_folder,
            cat_save_file=cat_save_file,
            cam_positions=cam_positions,
            focal_positions=focal_positions,
        )
