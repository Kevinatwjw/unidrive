# GS_Scene 全面改进方案 v2

> 针对 v1 反馈逐条修订，结合 DGGT/GaussianOcc/PixelGaussian/GaussianFormer-2 等开源代码的具体复用方案

---

## 〇、反馈澄清与修正

### Q1: Pixel Projection 对齐本身就是近密远疏

**正确**。体素投影到像素平面时，近处体素覆盖更多像素，远处覆盖更少——这就是物理层面的近密远疏。因此"近密远疏"不需要额外策略，而是**让高斯数量/密度直接跟随投影覆盖率**。后续方案 2 的连续 K 预测本质上就是在学这个映射。

### Q2: 离散档位仍然是硬编码

**已修正**。v2 方案改为 MLP 直接输出连续 importance score，通过 Sigmoid Top-k / soft masking 实现真正的连续可微预测，不再有离散档位。

### Q3: 首帧 RGB 要完整实现

**已修正**。v2 给出完整的 DGGT 代码复用方案，列出需要搬运的具体文件和适配改动。

### Q5: 训练时第一帧 RGB 作为全局参考先验

**已纳入**。训练时采样连续帧序列，取第一帧 6 视角 RGB 作为全局参考；推理时输入第一帧 RGB。

### Q7: Loss 需要重构而非堆砌

**已修正**。v2 给出完整的 Loss 架构重构方案。

### Q8: Diffusion 下阶段再做

**已确认**。本方案不含 diffusion 模块。

---

## 一、Loss 架构重构

### 1.1 当前问题诊断

当前 `criterion.py` 的问题：

1. **权重过多且相互干扰**：8 个独立 loss 项各有 lambda，调参空间过大
2. **几何监督缺乏稠密信号**：仅稀疏 LiDAR L1，深度缺少稠密梯度来源
3. **法线监督仅 cosine loss**：不够强（MeanAE=39°）
4. **Normal-Depth Consistency 和 Depth Smooth 作用重叠**
5. **正则化 loss 独立于 2D 渲染循环**：导致 3D 正则与 2D 监督脱节

### 1.2 重构后的 Loss 架构

```
L_total = L_2d + L_3d

L_2d = λ_sem · L_semantic
     + λ_geo · L_geometry
     + λ_rgb · L_rgb  (Phase 2+ 才启用)

L_geometry = L_depth + λ_normal · L_normal

L_depth = L_sparse_lidar       (稀疏 LiDAR 绝对深度)
        + λ_warp · L_warp_photo (depth-warp photometric，核心新增)

L_normal = L_angular_l1        (angular + L1 联合)
         + λ_nd · L_nd_consist (法线-深度一致性)

L_3d = λ_aux · L_semantic_aux  (3D OCC 对齐)
     + λ_reg · L_regularization (统一正则)
```

### 1.3 关键设计原则

1. **层级化**：L_total 只有 2 项（L_2d + L_3d），每级内部再细分
2. **阶段联动**：`PhaseScheduler` 只控制顶层 `λ_sem, λ_geo, λ_rgb`，内部子权重固定
3. **去除冗余**：`DepthSmoothLoss` 去除（被 depth-warp photometric 涵盖），合并法线 loss

### 1.4 Depth-Warp Photometric Loss（核心新增）

**需要复用的代码文件**：

| 来源 | 文件 | 搬运目标 | 用途 |
|------|------|---------|------|
| GaussianOcc | `utils/layers.py` 中 `BackprojectDepth`, `Project3D` | `GS_Scene/losses/warp_utils.py` | 反投影+投影 |
| GaussianOcc | `runner.py` 中 `compute_reprojection_loss` | `GS_Scene/losses/warp_loss.py` | SSIM+L1 光度损失 |
| Monodepth2 | SSIM 实现 | `GS_Scene/losses/warp_loss.py` | 结构相似度 |

**完整模块设计**：

```python
class DepthWarpPhotometricLoss(nn.Module):
    """通过 depth warp GT RGB 间接监督深度。

    数据流：
        render_depth(视角A) + K_A → BackprojectDepth → 3D 点
        → Project3D(T_A→B, K_B) → 像素坐标
        → grid_sample(GT_RGB_B) → warped_RGB
        → SSIM+L1(warped_RGB, GT_RGB_A)
        → 梯度回传到 render_depth → 改善深度

    Auto-masking（Monodepth2风格）：
        identity_loss = SSIM+L1(GT_RGB_B, GT_RGB_A)（不 warp）
        warp_loss = SSIM+L1(warped_RGB, GT_RGB_A)
        → 取 min → 遮挡/静止区域自动被 mask

    输入：
        render_depth:   [B, 1, H, W]   当前视角渲染深度
        gt_rgb_source:  [B, 3, H, W]   当前视角 GT RGB
        gt_rgb_target:  [B, 3, H, W]   目标视角 GT RGB
        K_source:       [B, 3, 3]      当前相机内参
        K_target:       [B, 3, 3]      目标相机内参
        T_s2t:          [B, 4, 4]      source→target 相对位姿

    输出：
        scalar loss
    """
```

**Warp 对象选择**（train.py 视角循环中）：

```python
# 对每个渲染视角 (b, t, v)，选择 warp 目标：
# 1. 空间相邻视角：(v+1)%6, (v-1)%6（6 相机环绕）
# 2. 时序相邻帧：同一相机的 t-1, t+1 帧
# → 每个视角产生 2-4 个 warp pair
for target_v in [(v+1)%V, (v-1)%V]:
    T_s2t = compute_relative_pose(sensor2ego[b,t,v], sensor2ego[b,t,target_v])
    loss += warp_loss(render_depth, gt_rgb[b,t,v], gt_rgb[b,t,target_v],
                      K[b,t,v], K[b,t,target_v], T_s2t)
```

### 1.5 改进后的法线 Loss

```python
class AngularL1NormalLoss(nn.Module):
    """Angular + L1 联合法线损失。

    参考: DN-Splatter (WACV 2025), Normal-GS (NeurIPS 2024)

    L = angular_loss + 0.5 * l1_loss

    输入：
        pred_normal: [B, 3, H, W]  解析法线
        gt_normal:   [B, 3, H, W]  GT 法线
        valid_mask:  [B, 1, H, W]  有效区域

    输出：
        scalar loss
    """
```

### 1.6 重构后 LossConfig

```python
@dataclass
class LossConfig:
    # === 顶层权重（PhaseScheduler 控制） ===
    lambda_semantic: float = 1.0
    lambda_geometry: float = 1.0
    lambda_rgb: float = 0.0  # Phase 2+ 启用

    # === 几何内部（固定，不随 phase 变） ===
    lambda_warp: float = 0.1      # depth-warp photometric
    lambda_normal: float = 1.0    # angular+L1 法线
    lambda_nd: float = 0.5        # 法线-深度一致性
    warp_ssim_weight: float = 0.85

    # === 3D 正则（固定） ===
    lambda_semantic_aux: float = 1.0
    lambda_reg: float = 0.1

    # === 通用 ===
    num_classes: int = 20
    ignore_index: int = 0
    min_depth: float = 0.1
    max_depth: float = 80.0
```

---

## 二、首帧多视角 RGB 特征引入（完整实现方案）

### 2.1 整体架构

```
训练输入：OCC体素 + 第一帧6视角RGB + 多帧GT RGB(监督用)
推理输入：OCC体素 + 第一帧6视角RGB

流程：
┌─────────────────────────────────────────────────┐
│  第一帧 RGB [6, 3, H, W]                        │
│       ↓                                          │
│  DINOv2 Patch Embed (frozen)                     │
│       ↓                                          │
│  [6, num_patches, 1024] → 多视角图像 token        │
│       ↓                                          │
│  Frame Attention + Global Attention (DGGT 风格)   │
│       ↓                                          │
│  image_feature: [6, H_p, W_p, C_img]            │
│                                                   │
│  3D 高斯位置 xyz [N*K, 3]                         │
│       ↓                                          │
│  Projector.compute(xyz, images, cameras, K)       │
│       ↓                                          │
│  sampled_rgb [N*K, 3]  (可见区域)                  │
│  sampled_feat [N*K, C_img] (图像特征)              │
│  visibility_mask [N*K]                            │
│                                                   │
│  ColorHead MLP: concat(gs_feat, sampled_feat)     │
│       ↓                                          │
│  gs_dict["rgb"] = sigmoid(color_logits) [N*K, 3] │
└─────────────────────────────────────────────────┘
```

### 2.2 需要从 DGGT 搬运的代码文件

```
从 GS_Scene/submodules/dggt/ 复制到 GS_Scene/models/image_encoder/

需要搬运的文件：
├── dggt/models/projector.py           → models/image_encoder/projector.py
├── dggt/models/sky.py                 → models/image_encoder/sky.py (参考 SkyGaussian 的投影采样范式)
├── dggt/layers/__init__.py            → models/image_encoder/layers/__init__.py
├── dggt/layers/patch_embed.py         → models/image_encoder/layers/patch_embed.py
├── dggt/layers/block.py               → models/image_encoder/layers/block.py
├── dggt/layers/attention.py           → models/image_encoder/layers/attention.py
├── dggt/layers/rope.py                → models/image_encoder/layers/rope.py
├── dggt/layers/mlp.py                 → models/image_encoder/layers/mlp.py
├── dggt/layers/swiglu_ffn.py          → models/image_encoder/layers/swiglu_ffn.py
├── dggt/layers/drop_path.py           → models/image_encoder/layers/drop_path.py
├── dggt/layers/layer_scale.py         → models/image_encoder/layers/layer_scale.py
├── dggt/layers/vision_transformer.py  → models/image_encoder/layers/vision_transformer.py

新建的适配文件：
├── models/image_encoder/__init__.py
├── models/image_encoder/rgb_encoder.py    (主入口，适配后的轻量版 Aggregator)
└── models/image_encoder/color_head.py     (颜色预测 MLP)
```

### 2.3 RGB 编码器详细设计

```python
class RGBEncoder(nn.Module):
    """首帧多视角 RGB 编码器。

    基于 DGGT Aggregator 架构的轻量适配版：
    - 使用 DINOv2-ViT-B/14 (而非 ViT-L) 作为 patch embed 降低显存
    - 减少 Alternating Attention 层数 (6层 而非 24层)
    - 保持 Frame Attention + Global Attention 交替结构

    输入：
        images: [B, 6, 3, H, W]  首帧6视角RGB (H=448, W=800)
                推理时也是这个，只需第一帧

    输出：
        image_tokens: [B, 6, num_patches, C_img]  多视角图像token
        image_feature: [B, 6, H_p, W_p, C_img]   2D特征图（用于投影采样）

    参数量：~85M (DINOv2-B frozen) + ~15M (Attention layers)
    显存：~6-8 GB (包含 DINOv2 前向 + Attention)
    """

    def __init__(
        self,
        img_size: int = 518,       # DINOv2 标准输入尺寸
        patch_size: int = 14,
        embed_dim: int = 768,      # ViT-B (比 DGGT 的 1024 更轻)
        depth: int = 6,            # 仅 6 层（DGGT 用 24 层）
        num_heads: int = 12,
        freeze_backbone: bool = True,  # 冻结 DINOv2 骨干
    ):
        super().__init__()
        # 复用 DGGT 的 Aggregator 架构，但用 ViT-B 和更少层数
        # patch_embed: "dinov2_vitb14_reg"
        # 关键: backbone 参数冻结，只训练 Attention 层
        ...

    def forward(self, images):
        """
        images: [B, 6, 3, H, W]

        Returns:
            image_tokens: [B, 6, P, C]   P = (H/14) * (W/14)
            image_feature: [B, 6, H_p, W_p, C]
        """
        B, S, C, H, W = images.shape
        # 1. DINOv2 Patch Embed (frozen)
        # 2. Frame Attention (帧内 patch 交互)
        # 3. Global Attention (跨帧 patch 交互)
        # 4. 输出 token 和 2D 特征图
        ...
```

### 2.4 RGB 注入到高斯属性

**核心问题**：如何把 RGB 作为高斯属性注入？

**方案**：在 `PredictionHeads` 中新增 `head_rgb`，输入包含体素语义特征 + 投影采样的图像特征。

```python
# === heads.py 修改 ===

class PredictionHeads(nn.Module):
    def __init__(self, dim=128, semantic_dim=20, rgb_feat_dim=0):
        ...
        # 新增: RGB 颜色预测头
        if rgb_feat_dim > 0:
            self.head_rgb = nn.Sequential(
                nn.Linear(dim + rgb_feat_dim, dim),
                nn.ReLU(inplace=True),
                nn.Linear(dim, dim // 2),
                nn.ReLU(inplace=True),
                nn.Linear(dim // 2, 3),
            )
            # 初始化: sigmoid 中心 → 灰色
            nn.init.zeros_(self.head_rgb[-1].bias)
        else:
            self.head_rgb = None

    def forward(self, features, memory=None, rgb_features=None):
        ...
        # RGB 预测
        if self.head_rgb is not None and rgb_features is not None:
            # rgb_features: [N, K, rgb_feat_dim] 来自投影采样
            rgb_input = torch.cat([features, rgb_features], dim=-1)
            rgb = self.head_rgb(rgb_input)  # [N, K, 3]
        else:
            rgb = None

        result = { "xyz": xyz, "rot": rot, "scale": scale,
                   "opacity": opacity, "sem": sem, "conf": conf }
        if rgb is not None:
            result["rgb"] = rgb
        return result


# === gaussian_adapter.py 修改 ===

class GaussianAdapter(nn.Module):
    def forward(self, raw_outputs, voxel_coords):
        ...
        # 6. RGB: sigmoid 映射到 [0, 1]
        if "rgb" in raw_outputs:
            rgb = torch.sigmoid(raw_outputs["rgb"])
        else:
            rgb = None
        ...
        result = { "xyz": ..., "rot": ..., "scale": ...,
                   "opacity": ..., "sem": ..., "gamma": ... }
        if rgb is not None:
            result["rgb"] = flatten(rgb)
        return result


# === train.py render_gaussians 修改 ===

def render_gaussians(gs_dict, ...):
    ...
    # 拼接: semantic + normal + (可选 RGB)
    if "rgb" in gs_dict:
        rgb_feats = gs_dict["rgb"].float()    # [M, 3]
        colors = torch.cat([sem_feats, analytic_normals, rgb_feats], dim=-1)
        total_color_dim = semantic_dim + 3 + 3
    else:
        colors = torch.cat([sem_feats, analytic_normals], dim=-1)
        total_color_dim = semantic_dim + 3
    ...
    # 渲染后拆分
    if "rgb" in gs_dict:
        rgb = rendered[..., semantic_dim+3:semantic_dim+6]
        result["rgb"] = rgb.permute(2,0,1).contiguous()
```

### 2.5 投影采样详细流程

在 `GeoRefiner.forward()` 中，获取高斯 xyz 后：

```python
# === geo_refiner.py 中新增 ===

def forward(self, sem_ids, coords, bev_map, batch_idxs=None,
            decode_mask=None, ref_images=None, ref_cameras=None, ref_intrinsics=None):
    """
    新增参数：
        ref_images:     [B, 6, 3, H, W]  首帧 6 视角 RGB
        ref_cameras:    [B, 6, 4, 4]     首帧 6 视角外参 (w2c)
        ref_intrinsics: [B, 6, 4, 4]     首帧 6 视角内参
    """
    ...
    # 正常获取 raw_outputs (包含 xyz logits)
    raw_outputs = self.heads(decoder_out, memory=memory_dec)

    # 如果有参考图像，做投影采样
    if ref_images is not None and self.rgb_encoder is not None:
        # 1. 编码首帧图像
        img_tokens, img_feat_2d = self.rgb_encoder(ref_images)
        # img_feat_2d: [B, 6, H_p, W_p, C_img]

        # 2. 从 raw xyz 计算物理坐标 (复用 GaussianAdapter 的逻辑)
        with torch.no_grad():
            phys_xyz = self._compute_physical_xyz(raw_outputs, coords_decode)

        # 3. 投影采样
        # 对每个 batch 的体素，投影到 6 个视角采样图像特征
        rgb_feat_list = []
        for b in range(B):
            batch_mask = (batch_idxs_decode == b) if batch_idxs_decode is not None else ...
            xyz_b = phys_xyz[batch_mask]  # [N_b, K, 3]
            xyz_flat = xyz_b.reshape(-1, 3)  # [N_b*K, 3]

            sampled_feat, proj_mask, _ = self.projector.compute(
                xyz=xyz_flat,
                train_imgs=ref_images[b],        # [6, 3, H, W]
                train_cameras=ref_cameras[b],     # [6, 4, 4]
                train_intrinsics=ref_intrinsics[b] # [6, 4, 4]
            )
            # sampled_feat: [N_visible, 3] (RGB mean)
            # proj_mask: [N_b*K] bool

            # 也可以采样图像特征 (更丰富):
            sampled_img_feat = self._sample_image_features(
                xyz_flat, img_feat_2d[b], ref_cameras[b], ref_intrinsics[b]
            )
            # sampled_img_feat: [N_b*K, C_img] (多视角加权平均)

            rgb_feat_list.append(sampled_img_feat.reshape(N_b, K, -1))

        rgb_features = torch.cat(rgb_feat_list, dim=0)  # [N_decode, K, C_img]
        raw_outputs["rgb_features"] = rgb_features

    # 最后 heads 的 RGB 分支用 rgb_features
    if "rgb_features" in raw_outputs:
        raw_outputs["rgb"] = self.heads.head_rgb(
            torch.cat([decoder_out, raw_outputs["rgb_features"]], dim=-1)
        )
    ...
```

### 2.6 训练/推理流程

```python
# === train.py 修改 ===

def train_step(...):
    ...
    # 取第一帧的 RGB 作为参考
    ref_images = gt_images[:, 0, :, :]     # [B, V=6, 3, H, W]
    ref_s2e = sensor2ego[:, 0, :, :]       # [B, V=6, 4, 4]
    ref_K = intrinsics[:, 0, :, :]         # [B, V=6, 3, 3]

    # 转换为 w2c
    ref_w2c = torch.inverse(ref_s2e)       # [B, V, 4, 4]
    # 扩展内参为 4x4
    ref_K_4x4 = eye_4x4.expand(B, V, -1, -1).clone()
    ref_K_4x4[:, :, :3, :3] = ref_K

    raw_outputs = model(
        sem_ids=sem_input,
        coords=coords,
        bev_map=bev_map,
        batch_idxs=batch_idxs,
        ref_images=ref_images,
        ref_cameras=ref_w2c,
        ref_intrinsics=ref_K_4x4,
    )
    ...
```

### 2.7 显存估计

| 组件 | 参数量 | 显存占用 |
|------|--------|---------|
| DINOv2-ViT-B/14 (frozen) | 85M | ~3 GB (仅前向，无梯度) |
| 6层 Frame+Global Attention | ~15M | ~2 GB |
| Projector (无参数) | 0 | ~0.5 GB (中间变量) |
| ColorHead MLP | ~0.5M | ~0.1 GB |
| **总增量** | **~100M** | **~5.5 GB** |

在 A100 40GB 上：基础 ~25GB + RGB 模块 ~5.5GB = ~30.5GB，可承受。

---

## 三、动态高斯数量（连续 MLP 预测）

### 3.1 核心思路

**不再用离散档位**。用 MLP 直接输出每个 query 的连续 importance score ∈ [0, 1]，作为 opacity 的 soft gate。

**关键参考**：
- GaussianFormer-2 (CVPR 2025)：概率高斯叠加，8.9% 即达到 v1 效果
- Sigmoid Top-k (2024)：连续可微的 top-k 选择
- SAD-Splat (2025)：语义感知 Hard Concrete 稀疏化

### 3.2 设计方案

```python
class ImportancePredictor(nn.Module):
    """连续 importance score 预测器。

    对每个体素的每个 query 预测一个 importance ∈ [0, 1]，
    作为 opacity 的 soft gate：
        effective_opacity = raw_opacity * importance

    通过 L1 sparsity loss 鼓励网络自动关闭不需要的 query。
    本质上就是让网络自己学习"近密远疏"。

    输入：
        features:     [N, K, dim]   Transformer 输出
        sem_onehot:   [N, C]        语义 one-hot
        radius:       [N]           到原点距离（物理坐标）
        voxel_types:  [N]           体素类型 (0=free, 1=boundary, 2=surface)

    输出：
        importance:   [N, K, 1]     连续 importance score
    """

    def __init__(self, dim=128, num_classes=20):
        super().__init__()
        # 条件输入: 距离 PE + 语义 + 体素类型
        self.cond_dim = 32
        self.cond_mlp = nn.Sequential(
            nn.Linear(1 + num_classes + 3, self.cond_dim),  # radius + sem + voxel_type
            nn.ReLU(),
        )
        # 主 MLP: feature + condition → importance
        self.importance_mlp = nn.Sequential(
            nn.Linear(dim + self.cond_dim, dim // 2),
            nn.ReLU(),
            nn.Linear(dim // 2, 1),
        )
        # 初始化: 略偏向 "全部保留"
        nn.init.constant_(self.importance_mlp[-1].bias, 2.0)

    def forward(self, features, sem_onehot, radius, voxel_types=None):
        N, K, _ = features.shape
        # 条件编码
        radius_feat = radius.unsqueeze(-1) / 50.0   # 归一化到 ~[0, 2]
        vt_onehot = F.one_hot(voxel_types.clamp(0, 2), 3).float() if voxel_types is not None \
            else torch.zeros(N, 3, device=features.device)
        cond_input = torch.cat([radius_feat, sem_onehot, vt_onehot], dim=-1)  # [N, 1+C+3]
        cond = self.cond_mlp(cond_input)  # [N, cond_dim]
        cond = cond.unsqueeze(1).expand(-1, K, -1)  # [N, K, cond_dim]

        # Importance 预测
        x = torch.cat([features, cond], dim=-1)  # [N, K, dim + cond_dim]
        importance = torch.sigmoid(self.importance_mlp(x))  # [N, K, 1]
        return importance
```

### 3.3 与 GaussianAdapter 的集成

```python
# gaussian_adapter.py 中
opacity = torch.sigmoid(raw_outputs["opacity"])

# importance gating（替代原来的 query_mask 硬编码）
if "importance" in raw_outputs:
    importance = raw_outputs["importance"]  # [N, K, 1]
    opacity = opacity * importance
```

### 3.4 Sparsity Loss

```python
# 加入正则化损失
class ImportanceSparsityLoss(nn.Module):
    """鼓励 importance 稀疏，自动学习关闭不需要的高斯。

    L = lambda * mean(importance)

    importance 越接近 0 的 query 越多 → 实际有效高斯越少 → 计算越高效
    """

    def __init__(self, target_ratio=0.5):
        super().__init__()
        self.target_ratio = target_ratio  # 目标保留比例

    def forward(self, importance):
        # importance: [N, K, 1]
        mean_imp = importance.mean()
        # 惩罚偏离 target_ratio 的部分
        loss = F.relu(mean_imp - self.target_ratio)
        return loss
```

### 3.5 为什么这比离散档位好？

| 特性 | 离散档位 {4,8,16,24} | 连续 importance |
|------|---------------------|-----------------|
| 可微性 | 需要 Gumbel-Softmax | 天然可微 |
| 灵活度 | 只有 4 种选择 | 每个 query 独立 [0,1] |
| 训练稳定性 | Gumbel 方差大 | 稳定 |
| 实现复杂度 | 需要 straight-through | 简单 sigmoid |
| 推理加速 | 必须全算再截断 | 可在 opacity < ε 时跳过 |

### 3.6 近密远疏 = importance 自然涌现

不再需要硬编码 `query_mask`。因为：
- 远处体素的投影面积小 → 渲染梯度弱 → importance 自然被压低
- 近处体素的投影面积大 → 渲染梯度强 → importance 自然被保持
- 加上 `radius` 作为条件输入，网络能直接学到距离-密度的映射

**原来的 `query_mask` 代码（geo_refiner.py L327-L350）可以完全删除**，改为：

```python
# 替代原来的硬编码 query_mask
importance = self.importance_predictor(
    decoder_out, occ_onehot_dec, radius, voxel_types_dec
)
raw_outputs["importance"] = importance
# 不再需要 query_mask！
```

---

## 四、语义 Dropout 改进

### 4.1 完整实现（替换 train.py L669-L674）

```python
def apply_semantic_dropout(
    sem_labels: Tensor,
    voxel_types: Tensor,
    epoch: int,
    total_epochs: int,
    num_classes: int = 20,
    max_rate: float = 0.2,
    training: bool = True,
) -> Tensor:
    """Curriculum + Spatial-Aware 语义噪声注入。

    Phase 1 (前 30%): clean GT → 建立基础
    Phase 2 (中 40%): 噪声率线性增长
    Phase 3 (后 30%): 稳定在 max_rate

    空间感知: boundary 体素 2× 噪声率，surface 体素 1× 噪声率

    Args:
        sem_labels:   [N] GT 语义标签
        voxel_types:  [N] 体素类型 (0=free, 1=boundary, 2=surface)
        epoch:        当前 epoch
        total_epochs: 总 epoch 数
        num_classes:  类别数
        max_rate:     最大噪声率
        training:     是否训练模式

    Returns:
        corrupted_sem: [N] 注入噪声后的语义标签
    """
    if not training:
        return sem_labels

    # Curriculum schedule
    warmup_frac, ramp_frac = 0.3, 0.4
    progress = epoch / max(total_epochs, 1)
    if progress < warmup_frac:
        base_rate = 0.0
    elif progress < warmup_frac + ramp_frac:
        t = (progress - warmup_frac) / ramp_frac
        base_rate = max_rate * t
    else:
        base_rate = max_rate

    if base_rate <= 0:
        return sem_labels

    # Spatial-aware: boundary 2× noise
    device = sem_labels.device
    rates = torch.full_like(sem_labels, base_rate, dtype=torch.float32)
    if voxel_types is not None:
        rates[voxel_types == 1] = min(base_rate * 2.0, 0.4)  # boundary

    noise_mask = torch.rand(sem_labels.shape, device=device) < rates
    rand_labels = torch.randint(0, num_classes, sem_labels.shape, device=device)
    return torch.where(noise_mask, rand_labels, sem_labels)
```

---

## 五、文件组织与搬运清单

### 5.1 需要从 DGGT 搬运的文件

```bash
# 一键搬运脚本
SRC=GS_Scene/submodules/dggt/dggt
DST=GS_Scene/models/image_encoder

mkdir -p $DST/layers

# 核心模块
cp $SRC/models/projector.py    $DST/projector.py
cp $SRC/models/sky.py          $DST/sky_reference.py  # 仅参考投影采样范式

# layers（DGGT 的 ViT 基础组件）
cp $SRC/layers/__init__.py             $DST/layers/__init__.py
cp $SRC/layers/patch_embed.py          $DST/layers/patch_embed.py
cp $SRC/layers/block.py                $DST/layers/block.py
cp $SRC/layers/attention.py            $DST/layers/attention.py
cp $SRC/layers/rope.py                 $DST/layers/rope.py
cp $SRC/layers/mlp.py                  $DST/layers/mlp.py
cp $SRC/layers/swiglu_ffn.py           $DST/layers/swiglu_ffn.py
cp $SRC/layers/drop_path.py            $DST/layers/drop_path.py
cp $SRC/layers/layer_scale.py          $DST/layers/layer_scale.py
cp $SRC/layers/vision_transformer.py   $DST/layers/vision_transformer.py
```

### 5.2 需要从 GaussianOcc 搬运的文件

```bash
SRC=GS_Scene/submodules/GaussianOcc
DST=GS_Scene/losses

# Depth warp 工具
# 从 utils/layers.py 提取 BackprojectDepth, Project3D → warp_utils.py
# 从 runner.py 提取 compute_reprojection_loss, SSIM → warp_loss.py
```

### 5.3 新建文件清单

| 文件 | 用途 | 来源 |
|------|------|------|
| `models/image_encoder/__init__.py` | 包入口 | 新建 |
| `models/image_encoder/rgb_encoder.py` | 首帧 RGB 编码器 | 基于 DGGT Aggregator 适配 |
| `models/image_encoder/color_head.py` | 颜色预测 MLP | 新建 |
| `models/importance_predictor.py` | 连续 K 预测 | 新建 |
| `losses/warp_utils.py` | BackprojectDepth, Project3D | 从 GaussianOcc 搬运 |
| `losses/warp_loss.py` | DepthWarpPhotometricLoss | 从 GaussianOcc 搬运+适配 |
| `losses/angular_normal_loss.py` | Angular+L1 法线 loss | 新建 |

### 5.4 需要修改的现有文件

| 文件 | 改动 |
|------|------|
| `models/heads.py` | 新增 `head_rgb`，`head_importance` 已由 `importance_predictor.py` 独立 |
| `models/gaussian_adapter.py` | 新增 `rgb` 通道处理，`importance` gating 替代 `query_mask` |
| `models/geo_refiner.py` | 集成 `RGBEncoder` + `Projector` + `ImportancePredictor`；删除硬编码 `query_mask` |
| `losses/criterion.py` | 重构为层级 Loss 架构 |
| `train.py` | 传入 `ref_images`/`ref_cameras`；集成 warp loss；替换语义 dropout |
| `configs/train_gs_scene.yaml` | 新增 RGB 编码器和 warp loss 配置项 |

---

## 六、显存总预算

| 组件 | 当前 | 改动后增量 | 累计 |
|------|------|-----------|------|
| 基础模型 + gsplat 渲染 | ~25 GB | — | 25 GB |
| Depth-Warp Loss (grid_sample) | — | +0.5 GB | 25.5 GB |
| RGBEncoder (DINOv2-B frozen + 6层Attn) | — | +5.5 GB | 31 GB |
| Projector 投影采样 | — | +0.5 GB | 31.5 GB |
| ColorHead MLP | — | +0.1 GB | 31.6 GB |
| ImportancePredictor | — | +0.1 GB | 31.7 GB |
| 渲染增加 RGB 通道 | — | +0.3 GB | 32 GB |
| **总计** | | | **~32 GB** |

A100 40GB 可承受。如需进一步压缩：
- 将 DINOv2-B → DINOv2-S（从 85M 降到 22M，显存省 ~2GB）
- 减少 Attention 层从 6→4
- 使用 `torch.cuda.amp` bf16

---

## 七、关键论文参考总表

| 论文 | 用途 | GitHub | 搬运文件 |
|------|------|--------|---------|
| **DGGT** | 图像编码器 + Projector | dggt/ (已有) | aggregator, projector, layers |
| **GaussianOcc** | Depth-warp RGB loss | GaussianOcc/ (已有) | layers.py, runner.py |
| **GaussianFormer-2** | 概率高斯 → importance 启发 | huang-yh/GaussianFormer | 思路参考 |
| **DN-Splatter** | Angular+L1 法线 loss | maturk/dn-splatter | loss 公式 |
| **DepthSplat** | 深度↔GS 双向 | cvg/depthsplat | warp 思路 |
| **Monodepth2** | Auto-masking, SSIM | nianticlabs/monodepth2 | SSIM 实现 |
| **Sigmoid Top-k** | 连续可微 top-k | — | importance 设计参考 |
| **SplatAD** | 自驾 GS SOTA | carlinds/splatad | 工程参考 |
| **PixelGaussian** | 前馈自适应密度 | — | importance 设计参考 |

---

## 八、实施路线图

### Phase 1: Loss 重构 + 几何监督强化（2 周）

1. 搬运 GaussianOcc warp 工具 → `warp_utils.py`, `warp_loss.py`
2. 实现 `DepthWarpPhotometricLoss`
3. 实现 `AngularL1NormalLoss`
4. 重构 `criterion.py` 为层级架构
5. 集成到 `train.py` 的视角渲染循环
6. 实现 `apply_semantic_dropout`（curriculum + spatial-aware）

**验证指标**：Depth AbsRel ↓ 30%+, Normal MeanAE ↓ 20%+

### Phase 2: 动态高斯数量（1 周）

1. 实现 `ImportancePredictor`
2. 集成到 `GeoRefiner` + `GaussianAdapter`
3. 删除硬编码 `query_mask`
4. 增加 `ImportanceSparsityLoss`

**验证指标**：渲染速度 ↑ 20%+，质量不降

### Phase 3: 首帧 RGB 特征引入（3-4 周）

1. 搬运 DGGT layers 到 `models/image_encoder/`
2. 实现 `RGBEncoder`（基于 Aggregator 适配）
3. 集成 `Projector` 投影采样
4. 实现 `head_rgb` + `ColorHead`
5. 修改 `render_gaussians` 支持 RGB 通道
6. 修改 `train.py` 传入首帧 RGB
7. 增加 RGB L1+SSIM loss

**验证指标**：PSNR > 0（当前为 0），视觉质量显著提升

### Phase 4 (下阶段): Diffusion 精修 — 暂不实施
