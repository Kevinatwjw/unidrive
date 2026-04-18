# FAQ: 表面体素筛选、u/v 形状调制与参考项目 Loss 设计

本文档回答三个核心问题：
1. HyRF 与 GS_Scene 中的表面体素筛选、voxel_types 与 decode_mask
2. u,v 形状指数作为 scale 调制因子的实现方案
3. 参考项目的 Loss 设计

---

## 1. 表面体素筛选与 voxel_types / decode_mask

### 1.1 重要澄清：HyRF 不使用体素

**HyRF** 基于 COLMAP 点云进行 3D 高斯重建，**没有体素概念**。HyRF 源码中**不存在** `voxel_types`、`decode_mask` 或表面体素筛选逻辑。这些概念属于 **GS_Scene** 的 Occ-to-GS 管线。

### 1.2 GS_Scene 中的 voxel_types 构建

`voxel_types` 由 `classify_surface_voxels` 在 `datasets/voxel_dataset.py` 中构建：

- **Geometric surface (level 2)**：至少一个 6 邻域邻居为空
- **Semantic boundary (level 1)**：6 邻居全占据但存在不同语义
- **Deep internal (level 0)**：6 邻居全占据且同语义，**被丢弃**

实现：6 邻域卷积统计邻居数，`geo_surface = occ_mask & (neighbor_count < 6)`，`sem_boundary` 通过语义差分判断。

### 1.3 decode_mask 的构建

`decode_mask` 在 `utils/aggregator.py` 的 `compute_decode_mask` 中构建，**仅推理时使用**：

- 动态体素：始终解码
- 静态体素：仅 Novel（首次出现）解码
- `decode_mask = dynamic_mask | novel_static_mask`

与 voxel_types 区别：voxel_types 用于正则化（如 loss_boundary_scale），decode_mask 用于节省 Transformer 计算量。

---

## 2. u,v 形状指数作为 scale 调制因子的实现

### 2.1 背景

QuadricFormer 的 u,v 用于 superquadric 隐式几何，在**自定义 CUDA 光栅化器**中参与渲染。GS_Scene 使用 gsplat，不改动光栅化器，只能通过调整 scale 近似锐利边缘。

### 2.2 设计思路

将 u,v 作为软调制因子：u,v 趋近 0 时压缩对应轴 scale，趋近 1 时保持原 scale。

### 2.3 代码修改

**PredictionHeads** (`models/heads.py`) 新增：
```python
self.head_uv = nn.Linear(dim, 2)
uv = self.head_uv(features)
return { ..., "uv": uv }
```

**GaussianAdapter** (`models/gaussian_adapter.py`) 在 scale 计算后：
```python
if "uv" in raw_outputs:
    uv = raw_outputs["uv"]
    u = torch.sigmoid(uv[..., :1]).clamp(0.05, 1.0)
    v = torch.sigmoid(uv[..., 1:]).clamp(0.05, 1.0)
    mod = torch.stack([u.squeeze(-1), v.squeeze(-1), torch.ones_like(u.squeeze(-1))], dim=-1)
    scale = scale * mod
```

---

## 3. 参考项目的 Loss 设计

### 3.1 HyRF

- 文件：`train.py`, `utils/loss_utils.py`
- 公式：`loss = (1 - lambda_dssim) * L1 + lambda_dssim * (1 - SSIM)`
- 函数：`l1_loss`, `ssim` 来自 loss_utils

### 3.2 QuadricFormer

- 文件：`loss/focal_loss.py`, `loss/lovasz_loss.py`, `loss/sem_geo_loss.py`, `loss/multi_loss.py`
- FocalLoss：语义分类，gamma=2, alpha=0.25
- LovaszLoss：Lovász-Softmax 优化 IoU
- Geo_Scal_Loss：几何占据 precision/recall/specificity 的 BCE
- Sem_Scal_Loss：每类 precision/recall/specificity 的 BCE
- MultiLoss 加权求和

### 3.3 MuDG

- 文件：`lvdm/models/ddpm3d.py`
- get_loss：L1 或 L2 (MSE)
- p_losses：loss_simple + original_elbo_weight * loss_vlb

### 3.4 GaussianWorld

- 与 QuadricFormer 相同，使用 GPD_LOSS 与 MultiLoss

### 3.5 GS_Scene

- 文件：`losses/criterion.py`, `losses/regularization_loss.py`
- RGB：L1 + lambda_ssim * (1-SSIM)
- Semantic：Focal + Lovász + 3D aux
- Geometric：深度 L1 + 法向余弦
- Regularization：loss_sparse, loss_hollow, loss_scale, loss_max_scale, loss_flatten, loss_boundary_scale
