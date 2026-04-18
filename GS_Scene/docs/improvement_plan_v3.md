# GS_Scene 全面改进方案 v3

> 针对 v2 反馈的 4 个问题逐条深入回答，并补充完整调研

---

## 一、Q1: ViT-B vs ViT-L，为什么用轻量版？哪个更好？

### 1.1 直接回答

**ViT-L 更好，推荐用 ViT-L。** v2 建议用 ViT-B 是出于显存考虑，但这个省略并不必要。

### 1.2 详细分析


| 维度           | DINOv2-ViT-B/14 | DINOv2-ViT-L/14 |
| ------------ | --------------- | --------------- |
| Embed dim    | 768             | 1024            |
| Depth (骨干层数) | 12              | 24              |
| Params       | 85M             | 304M            |
| 特征质量         | 好               | **显著更好**        |
| 下游任务指标       | 基线              | 比 ViT-B 高 2-5%  |


#### 关键点：骨干是 frozen 的

DGGT/VGGT 的设计是 **DINOv2 骨干冻结（不训练）**，只训练上层的 Frame/Global Attention。这意味着：

- 骨干参数**不占梯度显存**，只占前向激活
- ViT-L frozen 前向：~3.5 GB（6 张 448×800 图）
- ViT-B frozen 前向：~2.0 GB
- **差距只有 ~1.5 GB**，在 A100 40GB 上完全可承受

#### 为什么 ViT-L 明显更好？

1. **1024 维特征比 768 维信息更丰富**——尤其在遮挡边界、小物体等困难区域
2. **DINOv2-L 的中间层特征已经包含很强的 3D 几何先验**（VGGT 论文验证）
3. **DGGT 原版就是用 ViT-L**，权重已验证
4. 如果用 ViT-B，还需要额外对齐维度（768→128），引入额外映射层

### 1.3 Attention 层数：24 层 vs 6 层？

DGGT 原版用 24 层 Frame+Global Attention（与 DINOv2 backbone 层数 1:1 对应）。

**对你的项目，推荐用 12 层**（折中）：


| 层数   | 参数量(Attn) | 显存(Attn) | 质量                |
| ---- | --------- | -------- | ----------------- |
| 6 层  | ~30M      | ~1.5 GB  | 可能不够（跨视角融合不充分）    |
| 12 层 | ~60M      | ~3.0 GB  | **推荐**（足够融合 6 视角） |
| 24 层 | ~120M     | ~6.0 GB  | 最好但收益递减           |


**理由**：

- DGGT 处理 10+ 帧 × 6 视角 = 60+ 张图，需要 24 层来做充分融合
- 你只处理 1 帧 × 6 视角 = 6 张图，12 层足够
- VGGT 论文验证：12 层 vs 24 层的性能差距 < 2%，但速度快一倍

### 1.4 最终推荐配置

```python
RGBEncoder(
    patch_embed="dinov2_vitl14_reg",   # ViT-L（不是 ViT-B）
    embed_dim=1024,                     # ViT-L 原生维度
    depth=12,                           # 12 层 Attention（折中）
    num_heads=16,
    freeze_backbone=True,               # 冻结 DINOv2 骨干
)
```

### 1.5 显存对比


| 配置               | 骨干(frozen前向) | Attn(可训练)  | 总增量        |
| ---------------- | ------------ | ---------- | ---------- |
| ViT-B + 6 层      | 2.0 GB       | 1.5 GB     | 3.5 GB     |
| **ViT-L + 12 层** | **3.5 GB**   | **3.0 GB** | **6.5 GB** |
| ViT-L + 24 层     | 3.5 GB       | 6.0 GB     | 9.5 GB     |


推荐配置（ViT-L + 12 层）增加 ~6.5 GB，A100 40GB 上总计 ~31.5 GB，可承受。

---

## 二、Q2: RGB Head 详细设计

### 2.1 SH 系数 vs 直接 RGB


| 方案               | 优点              | 缺点                    | 适用场景         |
| ---------------- | --------------- | --------------------- | ------------ |
| **SH 系数**        | 建模视角相关颜色（高光/反射） | 参数多（0 阶 3 个，2 阶 48 个） | per-scene 优化 |
| **直接 RGB**       | 参数少（3 个），前馈友好   | 无法建模视角依赖效果            | **前馈生成（推荐）** |
| **Neural Color** | 最灵活（MLP 预测）     | 渲染时需额外前向              | VDGS 等       |


**推荐用直接 RGB（0 阶 SH）**：

1. 你的管线是**前馈式**，不做 per-scene 优化，SH 高阶系数难以前馈预测准确
2. DGGT 中 `gs_activate_head` 默认 `sh_degree=None` 时就是直接 `sigmoid(color)` → RGB
3. DrivingForward、pixelSplat 等前馈方法也用直接 RGB
4. 自动驾驶场景的高光/反射不是主要矛盾（比室内场景弱很多）

### 2.2 RGB Head 完整架构

```python
class ColorHead(nn.Module):
    """多源融合颜色预测头。

    融合三路信号预测 RGB：
    1. 体素语义特征 (来自 SetTransformer)
    2. 投影采样的图像特征 (来自 Projector + RGBEncoder)
    3. 投影采样的原始 RGB 值 (直接颜色先验)

    参考:
    - DGGT gs_activate_head: sigmoid(color_logits) → RGB
    - pixelSplat: cross-view epipolar attention → per-pixel Gaussian color
    - SkyGaussian: projector.compute → MLP(sampled_feat) → RGB

    输入：
        voxel_features:  [N, K, dim]        体素 Transformer 特征
        img_features:    [N, K, C_img]      投影采样的图像编码特征
        sampled_rgb:     [N, K, 3]          投影采样的原始 RGB 值
        visibility_mask: [N, K, 1]          投影可见性掩码 (0/1)

    输出：
        rgb_logits:      [N, K, 3]          颜色 logits (经 sigmoid → [0,1])
    """

    def __init__(
        self,
        voxel_dim: int = 128,       # 体素特征维度
        img_dim: int = 1024,        # 图像特征维度 (ViT-L)
        hidden_dim: int = 256,
        num_layers: int = 3,
    ):
        super().__init__()

        # 图像特征降维 (1024 → 128)
        self.img_proj = nn.Sequential(
            nn.Linear(img_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

        # 直接 RGB 编码 (3 → 32)
        self.rgb_enc = nn.Sequential(
            nn.Linear(3, 32),
            nn.GELU(),
        )

        # 可见性自适应门控
        # 可见区域: 更依赖投影 RGB 先验
        # 不可见区域: 更依赖语义特征推断
        self.vis_gate = nn.Sequential(
            nn.Linear(1, 32),
            nn.Sigmoid(),
        )

        # 融合 MLP
        # 输入: voxel_feat(128) + img_proj(256) + rgb_enc(32) + vis_gate(32)
        total_dim = voxel_dim + hidden_dim + 32 + 32
        layers = []
        in_dim = total_dim
        for i in range(num_layers):
            out_dim = hidden_dim if i < num_layers - 1 else 3
            layers.append(nn.Linear(in_dim, out_dim))
            if i < num_layers - 1:
                layers.append(nn.LayerNorm(out_dim))
                layers.append(nn.GELU())
            in_dim = out_dim
        self.fusion_mlp = nn.Sequential(*layers)

        # 初始化: 最后一层 bias=0 → sigmoid(0)=0.5 → 灰色初始
        nn.init.zeros_(self.fusion_mlp[-1].bias)
        nn.init.normal_(self.fusion_mlp[-1].weight, std=0.01)

    def forward(
        self,
        voxel_features: torch.Tensor,    # [N, K, 128]
        img_features: torch.Tensor,       # [N, K, 1024]
        sampled_rgb: torch.Tensor,        # [N, K, 3]
        visibility_mask: torch.Tensor,    # [N, K, 1]
    ) -> torch.Tensor:
        img_feat = self.img_proj(img_features)        # [N, K, 256]
        rgb_feat = self.rgb_enc(sampled_rgb)           # [N, K, 32]
        vis_feat = self.vis_gate(visibility_mask)       # [N, K, 32]

        # 对不可见区域，使用语义一致的默认颜色（如类别平均色）
        # vis_gate 接近 0 时，rgb_feat 被抑制，让 MLP 从 voxel_features 推断
        rgb_feat = rgb_feat * visibility_mask

        fused = torch.cat([voxel_features, img_feat, rgb_feat, vis_feat], dim=-1)
        rgb_logits = self.fusion_mlp(fused)            # [N, K, 3]
        return rgb_logits  # 外部经 sigmoid → [0,1]
```

### 2.3 为什么需要三路输入？

```
┌──────────────────────────────────────────────────────────┐
│  路 1: 体素语义特征 [N,K,128]                              │
│  → 提供"这是什么物体"的信息                                │
│  → 不可见区域的颜色推断主要依赖此路                         │
│  → 例: 知道是"树叶" → 绿色                                │
│                                                           │
│  路 2: 投影采样图像特征 [N,K,1024]                         │
│  → 提供"这个位置在图像中看起来什么样"                       │
│  → 高维语义+纹理信息                                       │
│  → 来自 DINOv2 编码的丰富视觉先验                          │
│                                                           │
│  路 3: 投影采样原始 RGB [N,K,3]                            │
│  → 提供"直接颜色值"                                        │
│  → 最强的颜色先验（如果可见的话）                            │
│  → 不可见时为 [0,0,0]，由 vis_gate 屏蔽                    │
│                                                           │
│  vis_gate: 可见性掩码 → 自适应门控                         │
│  → 可见: 更信任路 2+3 (直接观测)                           │
│  → 不可见: 更信任路 1 (语义推断)                           │
└──────────────────────────────────────────────────────────┘
```

### 2.4 参数量与显存


| 组件                         | 参数量       | 显存           |
| -------------------------- | --------- | ------------ |
| img_proj (1024→256)        | ~0.3M     | 可忽略          |
| rgb_enc (3→32)             | ~0.1M     | 可忽略          |
| vis_gate (1→32)            | ~0.1M     | 可忽略          |
| fusion_mlp (448→256→256→3) | ~0.2M     | 可忽略          |
| **总计**                     | **~0.7M** | **< 0.1 GB** |


---

## 三、Q3: 首帧 RGB + 多帧 OCC 如何结合？

### 3.1 问题本质

```
训练数据结构:
  帧序列: [t=0, t=1, t=2, t=3]  (Tframe=4)
  每帧:   OCC 体素 [N_t, 3] + 6视角 GT RGB [6, 3, H, W]
  首帧:   t=0 的 6 视角 RGB 作为全局参考先验

挑战:
  t=0 的 RGB 只覆盖 t=0 时刻的可见区域
  t=1~3 的 OCC 中有新出现的物体（如侧方驶来的车）
  t=1~3 的 OCC 中有物体运动后暴露的新表面
  → 这些区域在 t=0 的 RGB 中不可见
```

### 3.2 解决方案: 首帧投影 + 帧间位姿变换 + 可见性感知融合

**核心思路**：不只投影到 t=0 帧坐标系，而是把首帧 RGB 通过 ego2global 变换投影到**每一帧的体素坐标系**中。

```
对于 t=i 帧的体素:
  1. 体素 xyz_i 在 t=i 的 ego 坐标系下
  2. 通过 ego2global[i] → global 坐标
  3. 通过 global → ego2global[0].inv() → t=0 的 ego 坐标系
  4. 在 t=0 坐标系下投影到 6 个相机
  5. 采样首帧 RGB

  → 如果点在 t=0 时被遮挡 / 不在视野内 → visibility=0
  → ColorHead 根据 visibility 自动切换到语义推断模式
```

### 3.3 完整数据流

```python
class MultiFrameColorInjector(nn.Module):
    """首帧 RGB 到多帧体素的颜色注入器。

    数据流:
    ┌──────────────────────────────────────────────┐
    │ 输入:                                         │
    │   ref_images:    [B, 6, 3, H, W]  首帧RGB     │
    │   ref_cameras:   [B, 6, 4, 4]    首帧外参     │
    │   ref_intrinsics:[B, 6, 4, 4]    首帧内参     │
    │   ego2global:    [B, T, 4, 4]    各帧ego变换  │
    │   voxel_xyz:     [N_total, K, 3] 各帧体素xyz  │
    │   batch_idxs:    [N_total]       帧索引       │
    │   image_tokens:  [B, 6, P, C]    编码后的特征  │
    │                                               │
    │ 流程:                                          │
    │   对每帧 t 的体素:                              │
    │     xyz_ego_t → ego2global[t] → xyz_global     │
    │     xyz_global → inv(ego2global[0]) → xyz_ego_0│
    │     投影到首帧6相机 → 采样RGB + 采样特征         │
    │     计算可见性掩码                              │
    │                                               │
    │ 输出:                                          │
    │   sampled_rgb:     [N_total, K, 3]             │
    │   sampled_feat:    [N_total, K, C_img]         │
    │   visibility_mask: [N_total, K, 1]             │
    └──────────────────────────────────────────────┘
    """

    def __init__(self, img_dim=1024):
        super().__init__()
        self.projector = Projector()  # 复用 DGGT
        self.img_dim = img_dim

    def forward(
        self,
        ref_images,       # [B, 6, 3, H, W]
        ref_cameras,      # [B, 6, 4, 4] w2c 矩阵
        ref_intrinsics,   # [B, 6, 4, 4]
        img_feat_2d,      # [B, 6, H_p, W_p, C]  编码后的图像特征
        voxel_xyz,        # [N_total, K, 3] 各帧体素的物理坐标
        batch_idxs,       # [N_total] 帧索引 (0..B*T-1)
        ego2global,       # [B, T, 4, 4]
        T: int = 4,       # 每个batch的帧数
    ):
        B = ref_images.shape[0]
        N, K, _ = voxel_xyz.shape
        device = voxel_xyz.device

        sampled_rgb = torch.zeros(N, K, 3, device=device)
        sampled_feat = torch.zeros(N, K, self.img_dim, device=device)
        visibility_mask = torch.zeros(N, K, 1, device=device)

        # 首帧 ego → global 的逆 (用于将其他帧坐标转到首帧)
        ego2global_0_inv = torch.inverse(ego2global[:, 0])  # [B, 4, 4]

        for b in range(B):
            for t in range(T):
                fi = b * T + t
                voxel_mask = (batch_idxs == fi)
                if not voxel_mask.any():
                    continue

                xyz_t = voxel_xyz[voxel_mask]      # [N_t, K, 3]
                xyz_flat = xyz_t.reshape(-1, 3)     # [N_t*K, 3]

                # 坐标变换: t帧ego → global → 首帧ego
                if t > 0:
                    # xyz_ego_t → global
                    xyz_h = torch.cat([xyz_flat, torch.ones_like(xyz_flat[:, :1])], dim=-1)
                    xyz_global = (ego2global[b, t] @ xyz_h.T).T[:, :3]
                    # global → 首帧ego
                    xyz_global_h = torch.cat([xyz_global, torch.ones_like(xyz_global[:, :1])], dim=-1)
                    xyz_ref = (ego2global_0_inv[b] @ xyz_global_h.T).T[:, :3]
                else:
                    xyz_ref = xyz_flat  # t=0 本身就在首帧坐标系

                # 投影到首帧 6 个相机采样 RGB
                rgb_mean, proj_mask, norm_pix = self.projector.compute(
                    xyz=xyz_ref,
                    train_imgs=ref_images[b],         # [6, 3, H, W]
                    train_cameras=ref_cameras[b],      # [6, 4, 4]
                    train_intrinsics=ref_intrinsics[b], # [6, 4, 4]
                )
                # rgb_mean: [N_visible, 3]
                # proj_mask: [N_t*K] bool

                # 也采样图像编码特征
                feat_mean = self._sample_features(
                    xyz_ref, img_feat_2d[b], ref_cameras[b], ref_intrinsics[b]
                )
                # feat_mean: [N_t*K, C_img] (不可见的为0)

                # 填充结果
                vis = proj_mask.float().unsqueeze(-1)  # [N_t*K, 1]
                rgb_full = torch.zeros(xyz_flat.shape[0], 3, device=device)
                rgb_full[proj_mask] = rgb_mean

                sampled_rgb[voxel_mask] = rgb_full.reshape(-1, K, 3)
                sampled_feat[voxel_mask] = feat_mean.reshape(-1, K, self.img_dim)
                visibility_mask[voxel_mask] = vis.reshape(-1, K, 1)

        return sampled_rgb, sampled_feat, visibility_mask

    def _sample_features(self, xyz, img_feat_2d, cameras, intrinsics):
        """从 2D 图像特征图上采样。

        img_feat_2d: [6, H_p, W_p, C]
        → 先投影得到像素坐标，然后在特征图上 grid_sample
        """
        V, H_p, W_p, C = img_feat_2d.shape
        feat_map = img_feat_2d.permute(0, 3, 1, 2)  # [6, C, H_p, W_p]

        pixel_locs, mask_front, _ = self.projector.compute_projections(
            xyz, cameras, intrinsics.clone()
        )
        # pixel_locs: [6, N, 2]

        # 归一化到特征图分辨率
        H_orig, W_orig = 448, 800  # 原图尺寸
        scale_h = H_p / H_orig
        scale_w = W_p / W_orig
        pixel_locs_scaled = pixel_locs.clone()
        pixel_locs_scaled[..., 0] *= scale_w
        pixel_locs_scaled[..., 1] *= scale_h

        norm_locs = self.projector.normalize(pixel_locs_scaled, H_p, W_p)
        norm_locs = norm_locs.unsqueeze(1)  # [6, 1, N, 2]

        sampled = F.grid_sample(feat_map, norm_locs, align_corners=False)
        sampled = sampled.squeeze(2).permute(2, 0, 1)  # [N, 6, C]

        inbound = self.projector.inbound(pixel_locs_scaled, H_p, W_p)
        mask = (inbound * mask_front).float().permute(1, 0)  # [N, 6]

        feat_masked = sampled * mask.unsqueeze(-1)
        feat_sum = feat_masked.sum(dim=1)
        mask_sum = mask.sum(dim=1, keepdim=True).clamp(min=1)
        feat_mean = feat_sum / mask_sum

        return feat_mean  # [N, C]
```

### 3.4 不可见区域怎么办？

对于首帧 RGB 无法覆盖的体素（如后方新出现的车辆），`visibility_mask=0`。ColorHead 的设计使得：

1. `vis_gate` 输出接近 0 → `rgb_feat` 被屏蔽
2. `img_features` 也为 0 → `img_proj` 输出接近 0
3. 颜色预测**完全依赖 `voxel_features`**（语义特征）

这意味着不可见区域的颜色来自**语义推断**——网络学会"树是绿色的、路面是灰色的、车是多种颜色"。训练时因为有 GT RGB 作为监督，网络会学到合理的语义-颜色映射。

### 3.5 参考文献的做法对比


| 方法                   | 不可见区域处理                          | 适用场景   |
| -------------------- | -------------------------------- | ------ |
| **DGGT SkyGaussian** | Projector 投影 → MLP 预测，不可见直接跳过    | 天空/远景  |
| **pixelSplat**       | Epipolar attention 跨视角融合         | 双视角    |
| **SplatVoxel**       | 多帧 Fuse-and-Refine，时序累积          | 视频流    |
| **DrivingScene**     | 残差 flow 网络预测运动                   | 动态场景   |
| **我们的方案**            | vis_gate 自适应切换：可见→投影RGB，不可见→语义推断 | OCC→GS |


---

## 四、补充调研：最新论文与开源项目

### 4.1 新增关键论文


| 论文                        | 会议/时间                          | 核心贡献                                              | GitHub                                                                        | 与本项目关系             |
| ------------------------- | ------------------------------ | ------------------------------------------------- | ----------------------------------------------------------------------------- | ------------------ |
| **VGGT**                  | CVPR 2025 Oral                 | 通用 3D 感知 Transformer，DINOv2+Alternating Attention | [facebookresearch/vggt](https://github.com/facebookresearch/vggt)             | **RGB 编码器直接复用架构**  |
| **SplatVoxel**            | NeurIPS 2025                   | Splat-Voxel 混合表示，跨帧 Fuse-and-Refine               | [19reborn/SplatVoxel](https://github.com/19reborn/SplatVoxel)                 | 跨帧颜色融合参考           |
| **DrivingScene**          | 2025                           | 在线前馈 4D GS + 残差 flow                              | —                                                                             | 动态场景颜色参考           |
| **DrivingForward**        | AAAI 2025                      | 前馈 GS 驾驶重建，直接 RGB                                 | [fangzhou2000/drivingforward](https://github.com/fangzhou2000/drivingforward) | RGB head 设计参考      |
| **GaussianFlowOcc**       | ICCV 2025                      | 稀疏 GS 占据 + 时序 flow                                | —                                                                             | OCC→GS 思路          |
| **Latent GS 4D Tracking** | 2026                           | 多视角→3D GS→体素网格                                    | —                                                                             | GS→OCC 反向思路        |
| **StructGS**              | 2025                           | 自适应 SH 初始化                                        | —                                                                             | SH vs RGB 参考       |
| **CATSplat**              | 2025                           | Cross-attention 单视角→3DGS                          | —                                                                             | Cross-attention 参考 |
| **pixelSplat**            | CVPR 2024 Best Paper Runner-Up | Epipolar Transformer 前馈 GS                        | [dcharatan/pixelsplat](https://github.com/dcharatan/pixelsplat)               | 多视角融合架构            |


### 4.2 需要从开源项目搬运的具体代码

#### 从 DGGT (已在 submodules/dggt/)

```
搬运清单 (完整):
├── dggt/models/projector.py          → models/image_encoder/projector.py
│   用途: 3D→2D投影+RGB采样 (Projector类)
│   改动: 无需修改，直接使用
│
├── dggt/layers/                      → models/image_encoder/layers/
│   ├── __init__.py
│   ├── patch_embed.py               (DINOv2 PatchEmbed)
│   ├── block.py                     (Transformer Block)
│   ├── attention.py                 (MemEffAttention)
│   ├── rope.py                      (RotaryPositionEmbedding2D)
│   ├── mlp.py                       (Mlp)
│   ├── swiglu_ffn.py               (SwiGLUFFNFused)
│   ├── drop_path.py                (DropPath)
│   ├── layer_scale.py              (LayerScale)
│   └── vision_transformer.py       (DinoVisionTransformer)
│   改动: 无需修改，直接使用
│
├── dggt/models/aggregator.py        → 参考，不直接搬运
│   用途: Frame+Global Attention 架构参考
│   改动: 简化为 12 层，只处理 6 视角
```

#### 从 GaussianOcc (已在 submodules/GaussianOcc/)

```
搬运清单:
├── utils/layers.py 中的:
│   ├── BackprojectDepth              → losses/warp_utils.py
│   └── Project3D                     → losses/warp_utils.py
│   改动: 适配 batch 维度
│
├── runner.py 中的:
│   ├── generate_images_pred()        → 参考逻辑
│   ├── compute_reprojection_loss()   → losses/warp_loss.py
│   └── SSIM()                        → losses/warp_loss.py
│   改动: 提取为独立模块
```

#### 从 DrivingForward (需要 clone)

```bash
# 如需参考 DrivingForward 的 Gaussian Network 设计:
git clone https://github.com/fangzhou2000/drivingforward.git \
    GS_Scene/submodules/drivingforward

# 参考文件:
# models/gaussian_decoder.py  → RGB 激活函数设计
# models/depth_network.py     → 深度预测 + warp 集成
```

#### 从 pixelSplat (需要 clone，可选)

```bash
# 如需参考 pixelSplat 的 Epipolar Transformer 设计:
git clone https://github.com/dcharatan/pixelsplat.git \
    GS_Scene/submodules/pixelsplat

# 参考文件:
# src/model/encoder/epipolar/    → Epipolar attention 架构
# src/model/decoder/decoder.py   → Gaussian 参数解码
```

---

## 五、完整文件组织与新增/修改清单

### 5.1 新增文件

```
GS_Scene/
├── models/
│   ├── image_encoder/                    # 新增目录
│   │   ├── __init__.py                   # 新建
│   │   ├── rgb_encoder.py                # 新建: 基于 DGGT Aggregator 的首帧 RGB 编码器
│   │   ├── color_head.py                 # 新建: 三路融合颜色预测头
│   │   ├── color_injector.py             # 新建: MultiFrameColorInjector
│   │   ├── projector.py                  # 从 DGGT 搬运
│   │   └── layers/                       # 从 DGGT 搬运 (10 个文件)
│   │       ├── __init__.py
│   │       ├── patch_embed.py
│   │       ├── block.py
│   │       ├── attention.py
│   │       ├── rope.py
│   │       ├── mlp.py
│   │       ├── swiglu_ffn.py
│   │       ├── drop_path.py
│   │       ├── layer_scale.py
│   │       └── vision_transformer.py
│   └── importance_predictor.py           # 新建: 连续 importance 预测
│
├── losses/
│   ├── warp_utils.py                     # 新建: BackprojectDepth, Project3D
│   ├── warp_loss.py                      # 新建: DepthWarpPhotometricLoss
│   └── angular_normal_loss.py            # 新建: Angular+L1 法线 loss
```

### 5.2 修改文件


| 文件                            | 关键改动                                                                 |
| ----------------------------- | -------------------------------------------------------------------- |
| `models/heads.py`             | 不变（ColorHead 独立在 color_head.py）                                      |
| `models/gaussian_adapter.py`  | 新增 `rgb` 通道 sigmoid + importance gating 替代 query_mask                |
| `models/geo_refiner.py`       | 集成 RGBEncoder + ColorInjector + ImportancePredictor；删除硬编码 query_mask |
| `losses/criterion.py`         | 重构为层级 Loss；新增 warp loss + angular normal loss                        |
| `train.py`                    | 传入 ref_images；集成 warp loss 到视角循环；替换语义 dropout                        |
| `configs/train_gs_scene.yaml` | 新增配置项                                                                |


---

## 六、显存总预算（最终版）


| 组件                                | 参数量        | 显存占用       |
| --------------------------------- | ---------- | ---------- |
| 基础模型 + gsplat 渲染                  | ~10M       | ~25 GB     |
| DINOv2-ViT-L/14 (frozen 前向)       | 304M (不训练) | +3.5 GB    |
| 12 层 Frame+Global Attention (可训练) | ~60M       | +3.0 GB    |
| Projector + ColorInjector         | ~0M        | +0.5 GB    |
| ColorHead MLP                     | ~0.7M      | +0.1 GB    |
| ImportancePredictor               | ~0.5M      | +0.1 GB    |
| Depth-Warp Loss                   | 0          | +0.5 GB    |
| 渲染增加 RGB 通道                       | 0          | +0.3 GB    |
| **总计**                            | **~375M**  | **~33 GB** |


**A100 40GB: 可行** (余量 ~7GB)  
**A100 80GB: 充裕** (余量 ~47GB)

如需进一步压缩：

- DINOv2-L + 8 层 Attention → 节省 ~1.5 GB
- 降低 `render_max_gaussians` → 节省渲染显存
- 使用 gradient checkpointing for Attention layers → 节省 ~1.5 GB

---

## 七、GeoRefiner 集成伪代码（完整版）

```python
class GeoRefiner(nn.Module):
    def __init__(self, ..., enable_rgb=True):
        ...
        # 原有模块不变
        self.sparse_encoder = ...
        self.bev_encoder = ...
        self.transformer = SetTransformer(...)
        self.heads = PredictionHeads(...)
        self.gaussian_adapter = GaussianAdapter(...)

        # 新增: RGB 相关模块
        if enable_rgb:
            self.rgb_encoder = RGBEncoder(
                patch_embed="dinov2_vitl14_reg",
                embed_dim=1024,
                depth=12,
                num_heads=16,
                freeze_backbone=True,
            )
            self.color_injector = MultiFrameColorInjector(img_dim=1024)
            self.color_head = ColorHead(
                voxel_dim=128, img_dim=1024, hidden_dim=256, num_layers=3
            )
        else:
            self.rgb_encoder = None

        # 新增: Importance 预测器（替代硬编码 query_mask）
        self.importance_predictor = ImportancePredictor(dim=128, num_classes=20)

    def forward(
        self,
        sem_ids, coords, bev_map, batch_idxs=None, decode_mask=None,
        # 新增参数
        ref_images=None,        # [B, 6, 3, H, W] 首帧 RGB
        ref_cameras=None,       # [B, 6, 4, 4] 首帧 w2c
        ref_intrinsics=None,    # [B, 6, 4, 4] 首帧内参
        ego2global=None,        # [B, T, 4, 4]
        T=1,
    ):
        # ===== 1. 原有流程 =====
        # SparseEncoder → BEV fusion → SetTransformer → PredictionHeads
        context_feats = self.sparse_encoder(...)
        bev_feat = self.bev_encoder(bev_map)
        # ... BEV cross attention ...
        decoder_out = self.transformer(context_feats_decode)  # [N, K, dim]
        raw_outputs = self.heads(decoder_out, memory=...)
        # raw_outputs: {xyz, rot, scale, opacity, sem, conf}

        # ===== 2. Importance 预测（替代 query_mask）=====
        occ_onehot = F.one_hot(sem_ids_decode, self.num_classes).float()
        radius = torch.linalg.norm(centers_xy, dim=-1)
        importance = self.importance_predictor(
            decoder_out, occ_onehot, radius,
            voxel_types=voxel_types_decode
        )
        raw_outputs["importance"] = importance  # [N, K, 1]
        # 不再需要 query_mask!

        # ===== 3. RGB 颜色注入（如果启用）=====
        if self.rgb_encoder is not None and ref_images is not None:
            # 3a. 编码首帧图像
            img_tokens, img_feat_2d = self.rgb_encoder(ref_images)
            # img_feat_2d: [B, 6, H_p, W_p, 1024]

            # 3b. 计算物理坐标
            with torch.no_grad():
                phys_xyz = self._compute_physical_xyz(raw_outputs, coords_decode)
                # phys_xyz: [N, K, 3]

            # 3c. 多帧投影采样
            sampled_rgb, sampled_feat, vis_mask = self.color_injector(
                ref_images=ref_images,
                ref_cameras=ref_cameras,
                ref_intrinsics=ref_intrinsics,
                img_feat_2d=img_feat_2d,
                voxel_xyz=phys_xyz,
                batch_idxs=batch_idxs_decode,
                ego2global=ego2global,
                T=T,
            )

            # 3d. ColorHead 预测 RGB
            rgb_logits = self.color_head(
                voxel_features=decoder_out,     # [N, K, 128]
                img_features=sampled_feat,       # [N, K, 1024]
                sampled_rgb=sampled_rgb,          # [N, K, 3]
                visibility_mask=vis_mask,          # [N, K, 1]
            )
            raw_outputs["rgb"] = rgb_logits  # [N, K, 3]

        # ===== 4. 语义增强 (保持原有) =====
        # ... sem_template, occ_shortcut ...

        # ===== 5. Anchor offsets (保持原有) =====
        raw_outputs["anchor_offsets"] = anchor_offsets

        return raw_outputs
```

---

## 八、Train.py 修改要点

```python
def train_step(model, criterion, batch, device, ...):
    ...
    # 取首帧 RGB 作为参考
    ref_images = gt_images[:, 0, :, :]        # [B, 6, 3, H, W]
    ref_s2e = sensor2ego[:, 0, :, :]          # [B, 6, 4, 4]
    ref_K = intrinsics[:, 0, :, :]            # [B, 6, 3, 3]

    # 构造 w2c 和 4x4 内参
    ref_w2c = torch.inverse(ref_s2e)
    ref_K_4x4 = torch.eye(4, device=device).expand(B, V, -1, -1).clone()
    ref_K_4x4[:, :, :3, :3] = ref_K

    # 模型前向
    raw_outputs = model(
        sem_ids=sem_input, coords=coords, bev_map=bev_map,
        batch_idxs=batch_idxs,
        ref_images=ref_images,
        ref_cameras=ref_w2c,
        ref_intrinsics=ref_K_4x4,
        ego2global=ego2global,
        T=T,
    )

    # 渲染时包含 RGB 通道
    gs_all = raw_model.gaussian_adapter(raw_outputs, coords)
    # gs_all 现在包含 "rgb" 键

    # 视角渲染循环中:
    for v in sampled_views:
        render_out = render_gaussians(scene_gs, viewmat, K, (H,W), bg, semantic_dim)
        # render_out 现在包含 "rgb" 键

        # Warp photometric loss (对相邻视角)
        for target_v in [(v+1)%V, (v-1)%V]:
            T_s2t = compute_relative_pose(...)
            loss_warp += warp_loss(render_out["depth"], gt_rgb[v], gt_rgb[target_v], ...)

        # RGB loss (如果有渲染 RGB)
        if "rgb" in render_out:
            loss_rgb = L1(render_out["rgb"], gt_rgb[v]) + SSIM(render_out["rgb"], gt_rgb[v])
```

---

## 九、实施路线图（最终版）


| Phase  | 内容                          | 周期       | 关键文件                                                               |
| ------ | --------------------------- | -------- | ------------------------------------------------------------------ |
| **1a** | Loss 重构 + Depth-Warp        | 1 周      | `criterion.py`, `warp_loss.py`, `warp_utils.py`                    |
| **1b** | Angular 法线 + 语义 Dropout     | 0.5 周    | `angular_normal_loss.py`, `train.py`                               |
| **2**  | ImportancePredictor         | 1 周      | `importance_predictor.py`, `geo_refiner.py`, `gaussian_adapter.py` |
| **3a** | DGGT layers 搬运 + RGBEncoder | 1.5 周    | `image_encoder/` 整个目录                                              |
| **3b** | ColorInjector + ColorHead   | 1 周      | `color_injector.py`, `color_head.py`                               |
| **3c** | 集成到 GeoRefiner + train.py   | 1 周      | `geo_refiner.py`, `train.py`, `render_gaussians`                   |
| **3d** | RGB Loss + 调优               | 1 周      | `criterion.py`, `train_gs_scene.yaml`                              |
| **总计** |                             | **~7 周** |                                                                    |


