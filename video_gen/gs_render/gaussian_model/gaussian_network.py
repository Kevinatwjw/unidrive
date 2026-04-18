
import torch
from torch import nn
from .extractor import UnetExtractor, ResidualBlock
import torch.nn.functional as F

class GaussianNetwork(nn.Module):
    def __init__(
        self,
        semantic_dim=20,
        depth_dim=1,
        ray_dim=6,
        norm_fn='group',
        sem_ckpt_path="ckpt/semantic_enc/class_text_embed.pt",
        sem_out_dim=32,
        cond_dim=0,  # 全局条件维度（weather + daytime），0 表示不使用
    ):
        super().__init__()
        # ========================================================================
        # 1. 语义文本嵌入（CLIP 类别向量）与投影层
        # ========================================================================
        self.semantic_dim = semantic_dim  # 语义类别数，默认 20（0-19）
        self.sem_out_dim = sem_out_dim  # 语义投影后的维度（建议 32/64）
        self.cond_dim = cond_dim  # 全局条件维度（如 weather + daytime）

        # 1.1 载入离线生成的 CLIP 类别文本向量表
        # 形状: [C, D_text]，例如 [20, 512]
        class_text_embed = torch.load(sem_ckpt_path, map_location="cpu")
        if class_text_embed.shape[0] != semantic_dim:
            raise ValueError(
                f"class_text_embed.shape[0]={class_text_embed.shape[0]} "
                f"!= semantic_dim={semantic_dim}"
            )
        self.register_buffer(
            "class_text_embed",
            class_text_embed.float(),
            persistent=False,
        )

        # 1.2 可训练投影层：D_text -> sem_out_dim
        d_text = class_text_embed.shape[1]
        self.text_proj = nn.Linear(d_text, sem_out_dim, bias=False)

        # 1.3 轻量语义稳定层：1x1 Conv + ResidualBlock
        self.sem_stem = nn.Sequential(
            nn.Conv2d(sem_out_dim, sem_out_dim, kernel_size=1),
            nn.ReLU(inplace=True),
            ResidualBlock(sem_out_dim, sem_out_dim, norm_fn=norm_fn),
        )

        # ========================================================================
        # 2. 输入维度计算（语义不再 one-hot，改为 CLIP 投影）
        # ========================================================================
        # - sem_out_dim: CLIP 类别向量投影后的语义特征
        # - depth_dim=1: 深度特征（归一化深度值，单通道）
        # - ray_dim=6: 射线特征（Plucker 射线表示，6 维）
        # - cond_dim: 全局条件（weather/daytime），广播为常数通道
        # 输入形状: [B, sem_out_dim+1+6+cond_dim, H, W]
        self.input_dim = sem_out_dim + depth_dim + ray_dim + cond_dim
        
        # ========================================================================
        # 2. 编码器/解码器通道数配置
        # ========================================================================
        # 编码器通道数（从浅到深，逐层下采样时通道数增加）
        # 形状变化: [B, 27, H, W] -> [B, 64, H/2, W/2] -> [B, 96, H/4, W/4] -> [B, 128, H/8, W/8]
        self.enc_dims = [64, 96, 128]
        
        # 解码器通道数（从深到浅，逐层上采样时通道数减少）
        # 形状变化: [B, 128, H/8, W/8] -> [B, 96, H/4, W/4] -> [B, 64, H/2, W/2] -> [B, 64, H, W]
        # 注意：解码器通道数与编码器对应，便于 skip connection 拼接
        self.decoder_dims = [64, 96, 128]
        
        # Head 输出维度（用于生成最终的 3D 高斯属性）
        # 所有 head（旋转、尺度、不透明度、球谐函数、生命周期）都基于这个维度
        self.head_dim = 64  # 稍微加大 Head 维度以支持颜色解码

        # ========================================================================
        # 3. 球谐函数（Spherical Harmonics）配置
        # ========================================================================
        # 球谐函数阶数：用于表示视角相关的颜色变化
        # degree=3 表示使用 3 阶球谐函数，可以表示更复杂的颜色变化
        self.sh_degree = 3
        
        # 球谐函数系数数量计算：
        # degree=0: 1 个系数 (l=0)
        # degree=1: 4 个系数 (l=0,1 -> 1+3=4)
        # degree=2: 9 个系数 (l=0,1,2 -> 1+3+5=9)
        # degree=3: 16 个系数 (l=0,1,2,3 -> 1+3+5+7=16)
        # 公式: (degree + 1)^2 = 4^2 = 16
        # 每个 RGB 通道都需要 d_sh 个系数，所以总系数 = 3 * d_sh = 48
        self.d_sh = (self.sh_degree + 1) ** 2

        # ========================================================================
        # 4. 球谐函数掩码（SH Mask）
        # ========================================================================
        # 目的：对不同阶的球谐函数系数进行加权，抑制高阶项的影响
        # 原理：低阶项（degree=0,1）表示基础颜色和简单光照，高阶项表示复杂变化
        #       通过降低高阶项的权重，可以避免过拟合和渲染不稳定
        self.register_buffer(
            "sh_mask",
            torch.ones((self.d_sh,), dtype=torch.float32),  # 形状: [16]，初始全为 1
            persistent=False,  # 不保存到 checkpoint（因为可以从 sh_degree 计算）
        )
        # 设置掩码权重：
        # - degree=0: 权重 = 1.0（基础颜色，最重要）
        # - degree=1: 权重 = 0.1 * 0.25^1 = 0.025（一阶光照）
        # - degree=2: 权重 = 0.1 * 0.25^2 = 0.00625（二阶光照）
        # - degree=3: 权重 = 0.1 * 0.25^3 = 0.0015625（三阶光照）
        # 权重随阶数指数衰减，确保高阶项影响较小
        for degree in range(1, self.sh_degree + 1):
            # degree^2 到 (degree+1)^2 是当前阶的所有系数索引
            # 例如 degree=1: 索引 1-4 (4个系数), degree=2: 索引 4-9 (5个系数)
            self.sh_mask[degree**2 : (degree + 1) ** 2] = 0.1 * 0.25**degree

        # ========================================================================
        # 5. 几何编码器（U-Net 编码器部分）
        # ========================================================================
        # 功能：将多模态输入（语义+深度+射线）编码为多尺度特征
        # 输入: [B, sem_out_dim+1+6, H, W]
        # 输出: 三个尺度的特征图
        #   - feat1: [B, 64, H/2, W/2]  (浅层特征，细节丰富)
        #   - feat2: [B, 96, H/4, W/4]  (中层特征)
        #   - feat3: [B, 128, H/8, W/8] (深层特征，语义抽象)
        # 注意：depth 和 semantic 一起编码，因为它们都包含几何信息
        self.geometry_encoder = UnetExtractor(in_channel=self.input_dim, encoder_dim=self.enc_dims, norm_fn=norm_fn)

        # ========================================================================
        # 6. 解码器（U-Net 解码器部分，带 Skip Connection）
        # ========================================================================
        # 功能：将编码器特征逐步上采样，恢复原始分辨率，并融合多尺度信息
        
        # Level 3 解码器（最深层）
        # 输入: feat3 [B, 128, H/8, W/8]
        # 输出: up3 [B, 128, H/8, W/8]（经过两个残差块处理）
        # 作用：在最深层进行特征精炼
        self.decoder3 = nn.Sequential(
            ResidualBlock(self.enc_dims[2], self.decoder_dims[2], norm_fn=norm_fn),  # 128 -> 128
            ResidualBlock(self.decoder_dims[2], self.decoder_dims[2], norm_fn=norm_fn)  # 128 -> 128
        )

        # Level 2 解码器（中层）
        # 输入: [B, 128+96, H/4, W/4] = [B, 224, H/4, W/4]
        #   - up3 上采样后: [B, 128, H/4, W/4]
        #   - feat2 (skip connection): [B, 96, H/4, W/4]
        # 输出: up2 [B, 96, H/4, W/4]
        # 作用：融合深层语义特征和浅层细节特征
        self.decoder2 = nn.Sequential(
            ResidualBlock(self.enc_dims[1] + self.decoder_dims[2], self.decoder_dims[1], norm_fn=norm_fn),  # 224 -> 96
            ResidualBlock(self.decoder_dims[1], self.decoder_dims[1], norm_fn=norm_fn)  # 96 -> 96
        )

        # Level 1 解码器（最浅层）
        # 输入: [B, 96+64, H/2, W/2] = [B, 160, H/2, W/2]
        #   - up2 上采样后: [B, 96, H/2, W/2]
        #   - feat1 (skip connection): [B, 64, H/2, W/2]
        # 输出: up1 [B, 64, H/2, W/2]
        # 作用：融合所有尺度的特征，保留细节信息
        self.decoder1 = nn.Sequential(
            ResidualBlock(self.enc_dims[0] + self.decoder_dims[1], self.decoder_dims[0], norm_fn=norm_fn),  # 160 -> 64
            ResidualBlock(self.decoder_dims[0], self.decoder_dims[0], norm_fn=norm_fn)  # 64 -> 64
        )
        
        # 上采样层：将特征图尺寸放大 2 倍
        # 输入: [B, C, H, W] -> 输出: [B, C, 2H, 2W]
        # 使用双线性插值，保持特征平滑
        self.up = nn.Upsample(scale_factor=2, mode="bilinear")

        # ========================================================================
        # 7. 输出层（生成最终特征）
        # ========================================================================
        # 输入: [B, 64 + (sem_out_dim+1+6), H, W]
        #   - up1 上采样后: [B, 64, H, W]（解码器输出）
        #   - x_in (skip connection): [B, sem_out_dim+1+6, H, W]（原始输入，保留原始信息）
        # 输出: [B, 64, H, W]（head_dim 维的特征图）
        # 作用：将解码器特征与原始输入融合，生成用于预测 3D 高斯属性的特征
        self.out_conv = nn.Conv2d(self.decoder_dims[0] + self.input_dim, self.head_dim, kernel_size=3, padding=1)
        self.out_relu = nn.ReLU(inplace=True)  # 激活函数，引入非线性

        self.rot_head = nn.Sequential(
            nn.Conv2d(self.head_dim, self.head_dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.head_dim, 4, kernel_size=1),
        )
        self.scale_head = nn.Sequential(
            nn.Conv2d(self.head_dim, self.head_dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.head_dim, 3, kernel_size=1),
            nn.Softplus(beta=100)
        )
        self.opacity_head = nn.Sequential(
            nn.Conv2d(self.head_dim, self.head_dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.head_dim, 1, kernel_size=1),
            nn.Sigmoid()
        )
        self.lifespan_head = nn.Sequential(
            nn.Conv2d(self.head_dim, self.head_dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.head_dim, 1, kernel_size=1),
            nn.Softplus()
        )
        self.sh_head = nn.Sequential(
            nn.Conv2d(self.head_dim, self.head_dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.head_dim, 3 * self.d_sh, kernel_size=1),
        )

        # ========================================================================
        # 8. Opacity Head 初始化（提高初始 opacity 值）
        # ========================================================================
        # 问题：Sigmoid 默认输出 ~0.5，导致前景初始 opacity 太低
        # 解决：给最后一层 Conv 的 bias 设置正值，使 Sigmoid 输出更高
        # Sigmoid(1.0) ≈ 0.73, Sigmoid(2.0) ≈ 0.88
        # 设置 bias=1.0，让初始 opacity ≈ 0.73
        with torch.no_grad():
            # opacity_head[-2] 是最后一个 Conv2d（Sigmoid 之前）
            self.opacity_head[-2].bias.fill_(1.0)

    def forward(self, semantic, depth, rays, cond_vec=None):
        """
        前向传播：生成 3D 高斯属性。
        
        Args:
            semantic: [B, H, W] 或 [B, 1, H, W]，语义索引 0~19
            depth: [B, 1, H, W]，归一化深度
            rays: [B, 6, H, W]，Plucker 射线
            cond_vec: [B, cond_dim]，全局条件向量（weather + daytime），可选
            
        Returns:
            rot_out, scale_out, opacity_out, sh_out, lifespan_out, global_feat
        """
        # 1. 确保输入是 Long 类型（索引查表需要整数）
        if semantic.dtype != torch.long and semantic.dtype != torch.int64:
            semantic = semantic.long()

        # 2. 如果有 Channel 维度 (B, 1, H, W)，先压缩掉，变成 (B, H, W)
        if semantic.dim() == 4 and semantic.shape[1] == 1:
            semantic = semantic.squeeze(1)
            
        # 3. CLIP 类别向量查表： [B, H, W] -> [B, H, W, D_text]
        proj_table = self.text_proj(self.class_text_embed)  # [C, sem_out_dim]
        proj_table = proj_table.to(device=semantic.device, dtype=depth.dtype)

        # 3) embedding lookup（更规范）
        sem_small = F.embedding(semantic, proj_table)  # [B,H,W,sem_out_dim]

        # 4) map -> [B, sem_out_dim, H, W]
        sem_feat = sem_small.permute(0, 3, 1, 2).contiguous()
        sem_feat = self.sem_stem(sem_feat)

        # 5. 拼接语义/深度/射线输入： [B, sem_out_dim+1+6, H, W]
        x_in = torch.cat([sem_feat, depth, rays], dim=1)
        
        # 6. 拼接全局条件向量（如果有）
        # 将 cond_vec [B, cond_dim] 广播为 [B, cond_dim, H, W] 常数通道
        if self.cond_dim > 0:
            if cond_vec is None:
                raise ValueError(f"cond_vec is required when cond_dim={self.cond_dim} > 0")
            if cond_vec.dim() != 2 or cond_vec.shape[1] != self.cond_dim:
                raise ValueError(
                    f"cond_vec should be [B, {self.cond_dim}], got {cond_vec.shape}"
                )
            B, _, H, W = depth.shape
            cond_vec = cond_vec.to(device=depth.device, dtype=depth.dtype)
            # [B, cond_dim] -> [B, cond_dim, 1, 1] -> [B, cond_dim, H, W]
            cond_map = cond_vec[:, :, None, None].expand(B, self.cond_dim, H, W)
            x_in = torch.cat([x_in, cond_map], dim=1)  # [B, sem+1+6+cond, H, W]
          # 不再需要外部传入 img_feat，直接内部编码
        feat1, feat2, feat3 = self.geometry_encoder(x_in)

        global_feat = torch.mean(feat3, dim=(2, 3))

        # Level 3
        up3 = self.decoder3(feat3) # 输入仅为最深层特征
        up3 = self.up(up3)
        # Level 2 (Skip Connection from feat2)
        up2 = self.decoder2(torch.cat([up3, feat2], dim=1))
        up2 = self.up(up2)
        # Level 1 (Skip Connection from feat1)
        up1 = self.decoder1(torch.cat([up2, feat1], dim=1))
        up1 = self.up(up1)
        out = torch.cat([up1, x_in], dim=1)
        out = self.out_conv(out)
        out = self.out_relu(out)

        # rot head
        rot_out = self.rot_head(out)
        rot_out = torch.nn.functional.normalize(rot_out, dim=1)

        # scale head
        scale_out = torch.clamp_max(self.scale_head(out), 0.01)

        # opacity head
        opacity_out = self.opacity_head(out)

        # lifespan head (avoid zero lifespan)
        lifespan_out = self.lifespan_head(out) + 1e-2

        # sh head
        sh_out = self.sh_head(out)
        return rot_out, scale_out, opacity_out, sh_out, lifespan_out, global_feat
