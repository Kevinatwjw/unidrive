"""
高斯点云渲染模块 (Gaussian Point Cloud Rendering Module)

本模块负责将神经网络输出的高斯点云属性（位置、旋转、缩放、不透明度、球谐系数等）
聚合并渲染成新视角的图像。

## 核心功能

1. **点云聚合 (Point Cloud Aggregation)**
   - 从多个相机视角或时间帧收集高斯点云属性
   - 根据有效掩码筛选有效点
   - 将图像空间的特征图转换为点云表示

2. **新视角渲染 (Novel View Rendering)**
   - 使用 3D Gaussian Splatting 技术渲染新视角
   - 支持单帧模式 (SF) 和多帧模式 (MF)

## 工作原理

### 3D Gaussian Splatting 简介
- 将场景表示为大量 3D 高斯椭球体（Gaussian Ellipsoids）
- 每个高斯由以下属性定义：
  - **位置 (xyz)**: 3D 空间坐标
  - **旋转 (rotation)**: 四元数 [w, x, y, z]，控制椭球方向
  - **缩放 (scale)**: 3个轴的长度 [sx, sy, sz]
  - **不透明度 (opacity)**: α ∈ [0, 1]
  - **球谐系数 (SH coefficients)**: 用于表示视角相关的颜色变化

### 渲染流程
1. **数据收集**: 从 outputs 字典中提取各相机/帧的高斯属性
2. **有效点筛选**: 使用 pts_valid 掩码过滤无效点
3. **特征重组**: 将 [C, H, W] 格式的特征图转换为 [N, C] 的点云格式
4. **属性聚合**: 合并多个来源的点云属性
5. **光栅化渲染**: 调用 GaussianRasterizer 进行可微分的渲染

### 模式说明
- **SF (Single Frame)**: 使用单帧（frame_id=0）的所有相机数据
- **MF (Multi-Frame)**: 使用多帧（frame_id=-1, 1）的单个相机数据
"""
import torch
from .gaussian_renderer import render
from einops import rearrange

# 相机邻接关系映射表
# 用于多相机融合时确定相邻相机索引
# left_cam_dict: 当前相机的左侧相邻相机
# right_cam_dict: 当前相机的右侧相邻相机
left_cam_dict = {2:0, 0:1, 4:2, 1:3, 5:4, 3:5}
right_cam_dict = {0:2, 1:0, 2:4, 3:1, 4:5, 5:3}

def get_adj_cams(cam):
    """
    获取指定相机的相邻相机索引列表。
    
    用于多相机融合策略，返回当前相机及其左右相邻相机的索引。
    
    Args:
        cam: 相机索引 (0-5)
    
    Returns:
        包含 [当前相机, 左侧相机, 右侧相机] 的列表
    """
    adj_cams = [cam]
    adj_cams.append(left_cam_dict[cam])
    adj_cams.append(right_cam_dict[cam])
    return adj_cams

def pts2render(inputs, outputs, cam_num, novel_cam, novel_frame_id, bg_color, mode='MF'):
    """
    将高斯点云属性聚合并渲染成新视角图像。
    
    这是整个渲染流程的核心函数，负责：
    1. 从多个相机/帧收集高斯点云属性
    2. 筛选有效点并重组数据格式
    3. 调用高斯光栅化器进行渲染
    
    Args:
        inputs: 输入数据字典，包含原始图像等信息
            - inputs[('color', frame_id, scale)]: [B, num_cams, C, H, W] 图像数据
        outputs: 网络输出的高斯属性字典，结构为：
            - outputs[('cam', c)][('xyz', f, s)]: [B, H*W, 3] 3D 位置
            - outputs[('cam', c)][('rot_maps', f, s)]: [B, 4, H, W] 旋转四元数
            - outputs[('cam', c)][('scale_maps', f, s)]: [B, 3, H, W] 缩放参数
            - outputs[('cam', c)][('opacity_maps', f, s)]: [B, 1, H, W] 不透明度
            - outputs[('cam', c)][('sh_maps', f, s)]: [B, D_sh, H, W] 球谐系数
            - outputs[('cam', c)][('pts_valid', f, s)]: [B, H*W] 有效点掩码
            - outputs[('cam', c)][('FovX', f, s)]: [B] 水平视场角
            - outputs[('cam', c)][('FovY', f, s)]: [B] 垂直视场角
            - outputs[('cam', c)][('world_view_transform', f, s)]: [B, 4, 4] 世界到视图变换矩阵
            - outputs[('cam', c)][('full_proj_transform', f, s)]: [B, 4, 4] 完整投影变换矩阵
            - outputs[('cam', c)][('camera_center', f, s)]: [B, 3] 相机中心位置
        cam_num: 相机总数（通常为 6）
        novel_cam: 目标渲染的相机索引
        novel_frame_id: 目标渲染的帧索引
        bg_color: 背景颜色 RGB 元组，例如 (0.0, 0.0, 0.0) 表示黑色
        mode: 渲染模式
            - 'SF' (Single Frame): 使用单帧的所有相机数据
            - 'MF' (Multi-Frame): 使用多帧的单个相机数据
    
    Returns:
        novel: [B, C, H, W] 渲染得到的新视角图像
    """
    # 获取批次大小和图像尺寸
    bs, _, height, width = inputs[('color', 0, 0)][:, novel_cam, ...].shape
    render_novel_list = []
    # 逐批次处理
    for i in range(bs):
        # 初始化各属性的有效点列表
        xyz_i_valid = []      # 3D 位置列表
        # rgb_i_valid = []
        rot_i_valid = []       # 旋转四元数列表
        scale_i_valid = []     # 缩放参数列表
        opacity_i_valid = []    # 不透明度列表
        sh_i_valid = []        # 球谐系数列表
        # ==================== 模式 1: 单帧模式 (SF) ====================
        # 使用单帧（frame_id=0）的所有相机数据进行渲染
        # 适用于静态场景或单时刻的多视角融合
        if mode == 'SF':
            frame_id = 0
            # 遍历所有相机，收集每个相机的高斯属性
            for cam in range(cam_num):
                # 提取有效点掩码：布尔张量，标记哪些点是有效的
                valid_i = outputs[('cam', cam)][('pts_valid', frame_id, 0)][i, :]
                # 提取 3D 位置：[B, H*W, 3] -> [H*W, 3]
                xyz_i = outputs[('cam', cam)][('xyz', frame_id, 0)][i, :, :]
                # rgb_i = inputs[('color', frame_id, 0)][:, cam, ...][i, :, :, :].permute(1, 2, 0).view(-1, 3) # HWC
                
                # 提取旋转四元数：[B, 4, H, W] -> [H*W, 4]
                # permute(1, 2, 0): [4, H, W] -> [H, W, 4]
                # view(-1, 4): [H, W, 4] -> [H*W, 4]
                rot_i = outputs[('cam', cam)][('rot_maps', frame_id, 0)][i, :, :, :].permute(1, 2, 0).view(-1, 4)
                # 提取缩放参数：[B, 3, H, W] -> [H*W, 3]
                scale_i = outputs[('cam', cam)][('scale_maps', frame_id, 0)][i, :, :, :].permute(1, 2, 0).view(-1, 3)
                # 提取不透明度：[B, 1, H, W] -> [H*W, 1]
                opacity_i = outputs[('cam', cam)][('opacity_maps', frame_id, 0)][i, :, :, :].permute(1, 2, 0).view(-1, 1)
                # 提取球谐系数并重组维度：使用 einops 重组为 [H*W, D_sh, 3] 格式
                sh_i = rearrange(outputs[('cam', cam)][('sh_maps', frame_id, 0)][i, :, :, :], "p srf r xyz d_sh -> (p srf r) d_sh xyz").contiguous()

                # 只保留有效点，并添加到列表中
                xyz_i_valid.append(xyz_i[valid_i].view(-1, 3))
                # rgb_i_valid.append(rgb_i[valid_i].view(-1, 3))
                rot_i_valid.append(rot_i[valid_i].view(-1, 4))
                scale_i_valid.append(scale_i[valid_i].view(-1, 3))
                opacity_i_valid.append(opacity_i[valid_i].view(-1, 1))
                sh_i_valid.append(sh_i[valid_i])

        # ==================== 模式 2: 多帧模式 (MF) ====================
        # 使用多帧（frame_id=-1, 1）的单个相机数据进行渲染
        # 适用于时序场景或动态场景的新视角合成
        elif mode == 'MF':
            # 遍历前后两帧（-1 表示前一帧，1 表示后一帧）
            for frame_id in [-1, 1]:
                cam = novel_cam
                # 提取有效点掩码
                valid_i = outputs[('cam', cam)][('pts_valid', frame_id, 0)][i, :]
                # 提取 3D 位置
                xyz_i = outputs[('cam', cam)][('xyz', frame_id, 0)][i, :, :]
                # rgb_i = inputs[('color', frame_id, 0)][:, cam, ...][i, :, :, :].permute(1, 2, 0).view(-1, 3) # HWC
                    
                # 提取旋转四元数：[B, 4, H, W] -> [H*W, 4]
                rot_i = outputs[('cam', cam)][('rot_maps', frame_id, 0)][i, :, :, :].permute(1, 2, 0).view(-1, 4)
                # 提取缩放参数：[B, 3, H, W] -> [H*W, 3]
                scale_i = outputs[('cam', cam)][('scale_maps', frame_id, 0)][i, :, :, :].permute(1, 2, 0).view(-1, 3)
                # 提取不透明度：[B, 1, H, W] -> [H*W, 1]
                opacity_i = outputs[('cam', cam)][('opacity_maps', frame_id, 0)][i, :, :, :].permute(1, 2, 0).view(-1, 1)
                # 提取并重组球谐系数
                sh_i = rearrange(outputs[('cam', cam)][('sh_maps', frame_id, 0)][i, :, :, :], "p srf r xyz d_sh -> (p srf r) d_sh xyz").contiguous()

                # 只保留有效点
                xyz_i_valid.append(xyz_i[valid_i].view(-1, 3))
                # rgb_i_valid.append(rgb_i[valid_i].view(-1, 3))
                rot_i_valid.append(rot_i[valid_i].view(-1, 4))
                scale_i_valid.append(scale_i[valid_i].view(-1, 3))
                opacity_i_valid.append(opacity_i[valid_i].view(-1, 1))
                sh_i_valid.append(sh_i[valid_i])

        # ==================== 点云聚合 ====================
        # 将所有来源的点云属性拼接成统一的高斯点云表示
        pts_xyz_i = torch.concat(xyz_i_valid, dim=0)      # [N_total, 3]
        # pts_rgb_i = torch.concat(rgb_i_valid, dim=0)
        # pts_rgb_i = pts_rgb_i * 0.5 + 0.5
        rot_i = torch.concat(rot_i_valid, dim=0)          # [N_total, 4]
        scale_i = torch.concat(scale_i_valid, dim=0)        # [N_total, 3]
        opacity_i = torch.concat(opacity_i_valid, dim=0)    # [N_total, 1]
        sh_i = torch.concat(sh_i_valid, dim=0)             # [N_total, D_sh, 3]

        # ==================== 提取目标视角的相机参数 ====================
        # 这些参数用于将 3D 高斯投影到 2D 图像平面
        novel_FovX_i = outputs[('cam', novel_cam)][('FovX', novel_frame_id, 0)][i]  # 水平视场角
        novel_FovY_i = outputs[('cam', novel_cam)][('FovY', novel_frame_id, 0)][i]  # 垂直视场角
        # 世界坐标系到视图坐标系的变换矩阵（4x4）
        novel_world_view_transform_i = outputs[('cam', novel_cam)][('world_view_transform', novel_frame_id, 0)][i]
        # 完整的投影变换矩阵（4x4），包含视图变换和投影变换
        novel_function_proj_transform_i = outputs[('cam', novel_cam)][('full_proj_transform', novel_frame_id, 0)][i]
        # 相机中心在世界坐标系中的位置 [x, y, z]
        novel_camera_center_i = outputs[('cam', novel_cam)][('camera_center', novel_frame_id, 0)][i]

        # ==================== 高斯光栅化渲染 ====================
        # 调用底层渲染函数，使用 3D Gaussian Splatting 算法进行可微分渲染
        # 渲染过程：
        # 1. 将 3D 高斯投影到 2D 图像平面
        # 2. 计算每个像素的高斯贡献（alpha 混合）
        # 3. 使用球谐系数计算视角相关的颜色
        render_result_i = render(novel_FovX=novel_FovX_i,
                                  novel_FovY=novel_FovY_i,
                                  novel_height=height,
                                  novel_width=width,
                                  novel_world_view_transform=novel_world_view_transform_i,
                                  novel_full_proj_transform=novel_function_proj_transform_i,
                                  novel_camera_center=novel_camera_center_i,
                                  pts_xyz=pts_xyz_i,      # [N, 3] 高斯中心位置
                                  pts_rgb=None,            # 不使用预计算 RGB，改用 SH 系数
                                  rotations=rot_i,         # [N, 4] 旋转四元数
                                  scales=scale_i,          # [N, 3] 缩放参数
                                  opacity=opacity_i,       # [N, 1] 不透明度
                                  shs=sh_i,                # [N, D_sh, 3] 球谐系数
                                  bg_color=bg_color)       # 背景颜色
        # render 函数现在返回字典，包含 "render_color", "depth", "radii", "alpha"
        # 提取渲染图像并添加批次维度
        render_novel_i = render_result_i["render_color"]
        render_novel_list.append(render_novel_i.unsqueeze(0))

    # 将所有批次的渲染结果拼接
    novel = torch.concat(render_novel_list, dim=0)

    return novel
