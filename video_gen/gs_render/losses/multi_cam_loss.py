"""
多相机损失函数 (Multi-Camera Loss for Feed-Forward 3DGS)

本模块实现了 Feed-Forward 3D Gaussian Splatting 的完整损失函数，包括：
1. L1 Loss - 光度损失（色彩准确性）
2. SSIM Loss - 结构相似性损失（结构完整性）
3. LPIPS Loss - 感知损失（纹理真实感）
4. Smoothness Loss - 边缘感知平滑损失（几何正则化）

## 设计理念

不同于传统的时序自监督方法（基于光流和深度重投影），本损失函数完全基于**有监督渲染**：
- 输入：Occupancy 投影的语义和深度先验
- 输出：可微分渲染的 RGB 图像和深度图
- 目标：最小化渲染结果与真实 RGB 图像之间的差异

## 损失函数组成

$$
\\mathcal{L}_{total} = \\lambda_1 \\mathcal{L}_{L1} + \\lambda_2 \\mathcal{L}_{SSIM} + 
                      \\lambda_3 \\mathcal{L}_{LPIPS} + \\lambda_4 \\mathcal{L}_{Smooth}
$$

- **L1**: 像素级绝对误差，快速收敛，恢复低频颜色
- **SSIM**: 结构相似性，防止模糊，保持轮廓清晰
- **LPIPS**: 感知损失，生成高频纹理细节，提升真实感
- **Smoothness**: 深度平滑正则化，消除几何伪影

## 推荐权重

| Loss 组件 | 权重 λ | 作用 |
|-----------|--------|------|
| L1        | 0.8    | 色彩准确 |
| SSIM      | 0.2    | 结构完整 |
| LPIPS     | 0.05   | 纹理真实 |
| Smoothness| 0.01   | 几何干净 |
"""
import torch
import torch.nn.functional as F
from lpips import LPIPS

from .base_loss import BaseLoss
from .loss_util import compute_ssim_loss, compute_edg_smooth_loss


class MultiCamLoss(BaseLoss):
    """
    Feed-Forward 3DGS 的损失计算类。
    包含：L1、SSIM、LPIPS 和边缘感知平滑损失。
    """
    def __init__(self, cfg, rank):
        super(MultiCamLoss, self).__init__(cfg, rank)

        # 初始化 LPIPS 模型 (基于 VGG 特征提取器)
        # 将其移至对应的 GPU 并设为评估模式
        self.lpips = LPIPS(net="vgg").to(torch.device("cuda", rank)).eval()

        
        # 冻结 LPIPS 参数，不参与反向传播
        for param in self.lpips.parameters():
            param.requires_grad = False
    
    def forward(self, inputs, outputs, global_step=0):
        """
        计算总损失。
        
        Args:
            inputs: 来自 Dataset 的字典，包含：
                - 'gt_image': [B, 6, 3, H, W] 真值 RGB 图像
            outputs: 来自 ModelWrapper 的字典，包含：
                - 'render_images': [B, 6, 3, H, W] 渲染的 RGB 图像
                - 'render_depths': [B, 6, 1, H, W] 渲染的深度图（可选）
                - 'xyz': [B, N, 3] 高斯点云位置
                - 'opacity': [B, N, 1] 不透明度
            global_step: 当前训练迭代步数，用于 LPIPS Warmup
        
        Returns:
            total_loss: 标量，总损失
            loss_dict: 字典，包含各项损失的数值（用于日志记录）
        """
        loss_dict = {}
        
        # =========================================================
        # 1. 数据提取与维度展平
        # =========================================================
        gt_imgs = inputs['gt_image']          # [B, 6, 3, H, W]
        pred_imgs = outputs['render_images']  # [B, 6, 3, H, W]
        
        # 将 Batch 和 View 维度合并，批量计算 Loss
        # [B, 6, 3, H, W] -> [B*6, 3, H, W]
        B, V, C, H, W = pred_imgs.shape
        pred_flat = pred_imgs.view(-1, C, H, W)
        gt_flat = gt_imgs.view(-1, C, H, W)
        
        # =========================================================
        # 2. 光度损失 (L1 Loss)
        # =========================================================
        # 计算渲染图像与真值图像之间的像素级绝对误差
        # 作用：快速收敛，恢复场景的基础色调
        l1_loss = torch.abs(pred_flat - gt_flat).mean()
        loss_dict['loss/l1'] = l1_loss.item()
        
        # =========================================================
        # 3. 结构相似性损失 (SSIM Loss)
        # =========================================================
        # 比较图像的亮度、对比度和结构信息
        # 作用：防止模糊，保持物体轮廓清晰
        # compute_ssim_loss 返回 (1-SSIM)/2，即损失值
        ssim_loss = compute_ssim_loss(pred_flat, gt_flat).mean()
        loss_dict['loss/ssim'] = ssim_loss.item()
        
        # =========================================================
        # 4. 感知损失 (LPIPS Loss)
        # =========================================================
        # 使用预训练 VGG 网络提取深层特征，计算特征空间的距离
        # 作用：生成高频纹理细节，提升真实感，对抗"塑料感"
        # normalize=True 会自动将 [0, 1] 的输入缩放到 [-1, 1]
        lpips_loss = self.lpips(pred_flat, gt_flat, normalize=True).mean()
        loss_dict['loss/lpips'] = lpips_loss.item()
        
        # =========================================================
        # 5. 边缘感知平滑损失 (Smoothness Loss)
        # =========================================================
        # 计算渲染深度图的梯度，使用 RGB 边缘作为引导
        # 作用：几何正则化，防止高斯球"乱飞"，使表面平滑
        smooth_loss = torch.tensor(0.0, device=gt_flat.device)
        
        if 'render_depths' in outputs:
            # 提取深度图: [B, 6, 1, H, W] -> [B*6, 1, H, W]
            pred_depths = outputs['render_depths'].view(-1, 1, H, W)
            
            # 归一化深度图: 除以均值，消除绝对尺度的影响
            # 这样可以使 Loss 数值稳定，不受场景深度范围的影响
            mean_depth = pred_depths.mean(dim=(2, 3), keepdim=True) + 1e-7
            norm_depths = pred_depths / mean_depth
            
            # 计算边缘感知平滑损失
            # gt_flat 用于提取 RGB 边缘，作为深度突变的引导信号
            smooth_loss = compute_edg_smooth_loss(gt_flat, norm_depths)
            
        loss_dict['loss/smooth'] = smooth_loss.item()

        # =========================================================
        # 6. 总损失加权求和
        # =========================================================
        warmup_steps = 3000
        lpips_factor = min(max(float(global_step) / float(warmup_steps), 0.0), 1.0)
        loss_dict['stat/lpips_factor'] = lpips_factor

        total_loss = (
            self.lambda_l1 * l1_loss +
            self.lambda_ssim * ssim_loss +
            (self.lambda_lpips * lpips_factor) * lpips_loss +
            self.lambda_smooth * smooth_loss
        )
        
        loss_dict['loss/total'] = total_loss.item()
        
        return total_loss, loss_dict
