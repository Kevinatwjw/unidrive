import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
# from pytorch3d.transforms import axis_angle_to_matrix 


def axis_angle_to_matrix(axis_angle: torch.Tensor) -> torch.Tensor:
    """
    将轴角向量转换为旋转矩阵（使用 Rodrigues 公式）。
    
    Args:
        axis_angle: 形状为 (..., 3) 的张量，向量方向为旋转轴，模长为旋转角度（弧度）。
    
    Returns:
        旋转矩阵，形状为 (..., 3, 3)。
    """
    # 计算角度 theta = ||v||
    theta = torch.norm(axis_angle, p=2, dim=-1, keepdim=True)  # shape (..., 1)
    
    # 处理零角度情况
    eps = 1e-8
    small = theta < eps
    theta_safe = theta + eps
    
    # 归一化轴 n = v / theta
    n = axis_angle / theta_safe
    
    # 提取轴分量
    nx, ny, nz = n[..., 0:1], n[..., 1:2], n[..., 2:3]  # shape (..., 1)
    
    # 计算三角函数
    cos_t = torch.cos(theta)  # shape (..., 1)
    sin_t = torch.sin(theta)
    
    # 构建斜对称矩阵 [n]_×
    zeros = torch.zeros_like(nx)
    K = torch.stack([
        torch.cat([zeros, -nz, ny], dim=-1),
        torch.cat([nz, zeros, -nx], dim=-1),
        torch.cat([-ny, nx, zeros], dim=-1),
    ], dim=-2)  # shape (..., 3, 3)
    
    # 外积 n ⊗ n
    nnT = torch.stack([
        torch.cat([nx * nx, nx * ny, nx * nz], dim=-1),
        torch.cat([ny * nx, ny * ny, ny * nz], dim=-1),
        torch.cat([nz * nx, nz * ny, nz * nz], dim=-1),
    ], dim=-2)  # shape (..., 3, 3)
    
    # 单位矩阵
    shape = axis_angle.shape[:-1]
    I = torch.eye(3, dtype=axis_angle.dtype, device=axis_angle.device)
    I = I.view(*(1,) * len(shape), 3, 3).expand(*shape, 3, 3)
    
    # Rodrigues 公式: R = I*cos(θ) + (1-cos(θ))*n⊗n + sin(θ)*[n]_×
    one_minus_cos = 1.0 - cos_t
    R = I * cos_t.unsqueeze(-1) + nnT * one_minus_cos.unsqueeze(-1) + K * sin_t.unsqueeze(-1)
    
    # 对于小角度，使用近似
    R = torch.where(small.unsqueeze(-1).unsqueeze(-1), I, R)
    
    return R
# 
        
def vec_to_matrix(rot_angle, trans_vec, invert=False):
    """
    This function transforms rotation angle and translation vector into 4x4 matrix.
    """
    # initialize matrices
    b, _, _ = rot_angle.shape
    R_mat = torch.eye(4).repeat([b, 1, 1]).to(device=rot_angle.device)
    T_mat = torch.eye(4).repeat([b, 1, 1]).to(device=rot_angle.device)

    R_mat[:, :3, :3] = axis_angle_to_matrix(rot_angle).squeeze(1)
    t_vec = trans_vec.clone().contiguous().view(-1, 3, 1)

    if invert == True:
        R_mat = R_mat.transpose(1,2)
        t_vec = -1 * t_vec

    T_mat[:, :3,  3:] = t_vec

    if invert == True:
        P_mat = torch.matmul(R_mat, T_mat)
    else :
        P_mat = torch.matmul(T_mat, R_mat)
    return P_mat


class Projection(nn.Module):
    """
    This class computes projection and reprojection function. 
    """
    def __init__(self, batch_size, height, width, device):
        super().__init__()
        self.batch_size = batch_size
        self.width = width
        self.height = height
        
        # initialize img point grid
        img_points = np.meshgrid(range(width), range(height), indexing='xy')
        img_points = torch.from_numpy(np.stack(img_points, 0)).float()
        img_points = torch.stack([img_points[0].view(-1), img_points[1].view(-1)], 0).repeat(batch_size, 1, 1)
        img_points = img_points.to(device)
        
        self.to_homo = torch.ones([batch_size, 1, width*height]).to(device)
        self.homo_points = torch.cat([img_points, self.to_homo], 1)

    def backproject(self, invK, depth):
        """
        This function back-projects 2D image points to 3D.
        """
        depth = depth.view(self.batch_size, 1, -1)

        points3D = torch.matmul(invK[:, :3, :3], self.homo_points)
        points3D = depth*points3D
        return torch.cat([points3D, self.to_homo], 1)
    
    def reproject(self, K, points3D, T):
        """
        This function reprojects transformed 3D points to 2D image coordinate.
        """
        # project points 
        points2D = (K @ T)[:,:3, :] @ points3D

        # normalize projected points for grid sample function
        norm_points2D = points2D[:, :2, :]/(points2D[:, 2:, :] + 1e-7)
        norm_points2D = norm_points2D.view(self.batch_size, 2, self.height, self.width)
        norm_points2D = norm_points2D.permute(0, 2, 3, 1)

        norm_points2D[..., 0 ] /= self.width - 1
        norm_points2D[..., 1 ] /= self.height - 1
        norm_points2D = (norm_points2D-0.5)*2
        return norm_points2D        

    def forward(self, depth, T, bp_invK, rp_K):
        cam_points = self.backproject(bp_invK, depth)
        pix_coords = self.reproject(rp_K, cam_points, T)
        return pix_coords
        

def get_plucker_rays(intrinsics, c2w, H, W):
    """
    生成 Plücker 射线嵌入 (Direction + Moment).
    
    Args:
        intrinsics (Tensor): [B, 3, 3] or [B, 4, 4], 相机内参
        c2w (Tensor): [B, 4, 4], 相机到世界(或Ego)的变换矩阵
        H (int): 图像高度
        W (int): 图像宽度
        
    Returns:
        rays (Tensor): [B, 6, H, W]  (Channel-first format for CNN)
                       前3通道为 Direction d，后3通道为 Moment m = o x d
    """
    device = intrinsics.device
    B = intrinsics.shape[0]
    
    # 1. 生成像素网格 (Pixel Grid)
    # y: [B, H, W], x: [B, H, W]
    v, u = torch.meshgrid(
        torch.arange(H, device=device, dtype=torch.float32) + 0.5,
        torch.arange(W, device=device, dtype=torch.float32) + 0.5,
        indexing="ij",
    )
    # Stack pixel coords: [B, H, W, 3] -> (u, v, 1)
    uv1 = torch.stack([u, v, torch.ones_like(u)], dim=-1).unsqueeze(0).expand(B, -1, -1, -1)
    
    # 2. 计算相机坐标系下的方向向量 (Camera Space Directions)
    # rays_cam = uv * invK.T
    # [B, H, W, 3] -> [B, H*W, 3] @ [B, 3, 3] -> [B, H*W, 3] -> [B, H, W, 3]
    # 注意：如果 intrinsics 是 4x4，取前 3x3
    inv_K = torch.linalg.inv(intrinsics[:, :3, :3])
    uv1_flat = uv1.view(B, H * W, 3)  # [B, H*W, 3]
    rays_d_cam_flat = uv1_flat @ inv_K.transpose(1, 2)  # [B, H*W, 3]
    rays_d_cam = rays_d_cam_flat.view(B, H, W, 3)  # [B, H, W, 3]
    
    # 3. 转换到世界/Ego坐标系 (World Space Directions)
    # d_world = rays_cam * R.T (which is equivalent to R * rays_cam^T)
    # [B, H, W, 3] -> [B, H*W, 3] @ [B, 3, 3] -> [B, H*W, 3] -> [B, H, W, 3]
    rot = c2w[:, :3, :3]
    rays_d_cam_flat = rays_d_cam.view(B, H * W, 3)  # [B, H*W, 3]
    d_world_flat = rays_d_cam_flat @ rot.transpose(1, 2)  # [B, H*W, 3]
    d_world = d_world_flat.view(B, H, W, 3)  # [B, H, W, 3]
    
    # 归一化方向向量
    d_world = F.normalize(d_world, dim=-1, eps=1e-9)
    
    # 4. 计算射线原点 (Ray Origins)
    # o: [B, 3] -> [B, 1, 1, 3] -> Expand to [B, H, W, 3]
    o_world = c2w[:, :3, 3].view(B, 1, 1, 3).expand_as(d_world)
    
    # 5. 计算普吕克力矩 (Plücker Moment)
    # m = o x d
    m = torch.cross(o_world, d_world, dim=-1)
    
    # 6. 拼接并调整维度 (Concatenate and Permute)
    # [B, H, W, 6] -> [B, 6, H, W]
    plucker = torch.cat([d_world, m], dim=-1).permute(0, 3, 1, 2)
    
    return plucker
