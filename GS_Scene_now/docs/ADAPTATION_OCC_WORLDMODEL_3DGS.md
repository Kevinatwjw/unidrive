# Occ-driven World Model + Feed-forward 3DGS 适配方案详解

本文档结合已 clone 的 HyRF、QuadricFormer、MuDG、GaussianWorld、ALOcc 等项目的**具体代码**，详细说明各方案在你当前 GS_Scene 框架中的适配思路与实现路径。

---

## 一、当前架构速览

你的 pipeline 核心流程：

```
Occ 体素 (coords, sem_labels) 
  → SparseEncoder (3D U-Net) 
  → SetTransformer (per-voxel K queries) 
  → PredictionHeads (xyz, rot, scale, opacity, sem, conf)
  → GaussianAdapter (物理映射)
  → render_gaussians (gsplat)
  → 2D semantic/depth/normal loss
```

**关键文件**：
- `models/sparse_encoder.py`：稀疏 3D CNN
- `models/transformer.py`：SetTransformer，固定 K 个 query 每体素
- `models/heads.py`：输出头
- `models/gaussian_adapter.py`：Occ 坐标 → 物理高斯
- `train.py`：train_step、_assemble_scene_for_render、dynamic-only aux、scene flow

---

## 二、方案 1：HyRF 范式解耦表征 (Occ-to-Geometry)

### 2.1 HyRF 核心机制（代码依据）

**HyRF `scene/gaussian_model.py` L95-121**：

```python
def get_gaussians(self, camera=None, culling_mask=None):
    xyz = self.get_xyz[culling_mask]
    viewdir = (xyz - camera.camera_center)  # 视角相关
    neural_scale, neural_rotation, neural_opacity, neural_rgb = self.field(xyz, viewdir)
    explicit_scale, explicit_opacity, explicit_rgb = self.get_scale[...], ...
    scale = scaling_activation(neural_scale) * torch.sigmoid(explicit_scale)  # 神经场 × 显式
    opacity = opacity_activation(neural_opacity + explicit_opacity)
    rgb = rgb_activation(neural_rgb + explicit_rgb)
```

**HyRF `utils/field_utils.py`**：`GaussianField` 使用 **hash grid + MLP** 编码 `(xyz, viewdir)` → `(scale, rotation, opacity, rgb)`。显式高斯只存 `xyz, scale, rgb, opacity` 等紧凑参数，其余由神经场预测。

### 2.2 适配到你的框架

**目标**：低频 Occ 用 grid 神经场，仅在**表面边界体素**生成显式高斯，减少冗余。

**适配策略**：

| 步骤 | 实现思路 | 涉及文件 |
|------|----------|----------|
| 1. 表面体素筛选 | 用 `voxel_types`（已有 classify_surface_voxels）或 `internal_mask` 区分 surface vs internal，仅对 surface 体素跑 SetTransformer + Heads | `models/geo_refiner.py` |
| 2. 低频神经场 | 在 SparseEncoder 输出上接轻量 hash-grid + MLP（参考 HyRF `field_utils.py`），对**全部体素**预测 geometry/opacity 的残差；显式高斯只存 surface 的 xyz + 残差 | 新建 `models/neural_field.py` |
| 3. 混合渲染 | 渲染时：显式高斯 splatting + 神经场背景（或仅用显式，神经场作正则） | `train.py` render 分支 |

**最小侵入改动**：先做「表面体素筛选」——在 `decode_mask` 中仅解码 `voxel_types==2`（几何表面）或 `voxel_types==1`（语义边界），内部体素跳过，可立即减少 ~50%+ 的 Transformer 计算。

**参考代码**：
- `submodules/HyRF/utils/field_utils.py`：`GaussianField` 的 `geo_encoding`、`rad_encoding`
- `submodules/HyRF/scene/gaussian_model.py`：`get_gaussians` 的 neural × explicit 融合

---

## 三、方案 2：超二次曲面 (Superquadrics) 替代标准高斯

### 3.1 QuadricFormer 核心机制（代码依据）

**QuadricFormer `model/head/superquadric_occ_head_prob.py` L60-84**：

```python
def anchor2gaussian(self, anchor):
    xyz = cartesian(anchor, self.pc_range)
    gs_scales = safe_sigmoid(anchor[..., 3:6])  # scale
    rot = anchor[..., 6:10]                     # quat
    opas = safe_sigmoid(anchor[..., 10:11])
    uv = safe_sigmoid(anchor[..., 11:13])        # u, v 形状指数
    u = self.u_range[0] + (self.u_range[1] - self.u_range[0]) * uv[..., :1]
    v = self.v_range[0] + (self.v_range[1] - self.v_range[0]) * uv[..., 1:]
    return SuperQuadricPrediction(means=xyz, scales=gs_scales, rotations=rot, 
                                  opacities=opas, u=u, v=v, semantics=semantics)
```

**SuperquadricPrediction**：在标准高斯 (scale, rot) 基础上增加 `u, v`（形状指数，控制方/圆程度）。`u=v=1` 近似椭球，`u,v→0` 趋近长方体。

**QuadricFormer `model/lifter/superquadric_lifter.py`**：anchor 含 `[xyz, scale, rots, opacity, u, v, semantic]`，u/v 为可学习参数。

### 3.2 适配到你的框架

**难点**：标准 3DGS 光栅化器（gsplat）假设**椭球高斯**，Superquadric 需要自定义渲染或近似。

**适配策略**：

| 选项 | 实现方式 | 复杂度 |
|------|----------|--------|
| A. 近似渲染 | 将 superquadric 用多椭球近似，或 u/v 映射为 scale 各向异性增强，仍用 gsplat | 低 |
| B. 替换光栅化 | 引入 QuadricFormer 的 `local_aggregate_prob_sq`（CUDA 核）做 superquadric 占据聚合 | 高 |
| C. 混合头 | 对**动态小目标**（行人、自行车）用标准高斯；对**大刚体**（卡车、建筑）用 superquadric 头，训练时用 QuadricFormer 的 LocalAggregator 做 3D 占据 loss，2D 仍用标准 splatting | 中 |

**推荐**：先做 **C 的简化版**——在 `PredictionHeads` 中增加 `u, v` 两个输出头，`GaussianAdapter` 将 u/v 映射为 scale 的调制因子（例如 `scale_eff = scale * f(u,v)`），不改光栅化，仅用形状先验改善几何。等稳定后再考虑接入 QuadricFormer 的 LocalAggregator 做 3D 监督。

**参考代码**：
- `submodules/QuadricFormer/model/head/superquadric_occ_head_prob.py`：`anchor2gaussian`、`SuperQuadricPrediction`
- `submodules/QuadricFormer/model/lifter/superquadric_lifter.py`：anchor 参数化

---

## 四、方案 3：不透明度感知泊松映射 (Opacity-aware Poisson)

### 4.1 文献机制

将高斯有效不透明度视为**泊松过程的事件强度**，用首次到达事件做稳定聚合，避免直接 alpha-blending 的梯度爆炸/消失。

### 4.2 适配到你的框架

**当前**：`GaussianAdapter` 直接输出 `opacity = sigmoid(raw)`，渲染时 alpha-composite。

**适配思路**：在 **3D 占据 loss** 路径（`criterion(pred_3d, batch_3d, calc_2d=False)`）中，用泊松式聚合替代简单投票：

- 对每个体素，收集其邻域内所有高斯对该体素的「有效不透明度」贡献
- 用 `1 - exp(-sum(opacity_i * overlap_i))` 形式的泊松到达概率作为 pred_occ
- 与 `voxel_label` 做 BCE/Lovász

**实现位置**：`losses/` 中新建 `poisson_occ_loss.py`，或在 `SparsityRegularizationLoss` 旁增加 `PoissonOccAggregator`。

**注意**：你已有 3D Lovász + 2D 语义，泊松映射主要提升 **Occ→高斯** 这条路径的梯度稳定性，可作为可选模块做 ablation。

---

## 五、方案 4：流式稀疏查询 (S2GO / GaussianWorld)

### 5.1 GaussianWorld 核心机制（代码依据）

**GaussianWorld `model/segmentor/gaussian_segmentor_stream.py` L61-90**：

```python
def forward(self, imgs, metas, label, history_anchor=None):
    if history_anchor is None:
        anchor, instance_feature = self.obtain_anchor(img_feats, metas)
    else:
        prev_anchor, instance_feature = history_anchor
        pred_anchor, instance_feature = self.future_decoder(prev_anchor, metas, instance_feature)
        anchor, instance_feature = self.obtain_anchor(img_feats, metas, pred_anchor, instance_feature)
    output_dict = {'history_anchor': [anchor[-1].detach(), instance_feature.detach()]}
```

**GaussianWorld `model/decoder/gaussian_decoder_stream.py` L47-92**：

```python
def warp_anchor(self, anchors, metas, instance_features):
    # ego 运动：lidar2global 变换，将上一帧 anchor 的 xyz warp 到当前帧
    prev2cur = inv(lidar2global[F]) @ lidar2global[:F]
    new_xyz = prev2cur @ [xyz, 1]
    # 超出边界的 anchor 用 prior 填充
    fill_anchor = anchor_prior[mask]
    anchors_warp = cat([anchors_warp, fill_anchor])
```

**核心**：维护 `history_anchor`（上一帧的 anchor + instance_feature），用 `future_decoder` 做 ego warp + 填充，再与当前帧 `obtain_anchor` 融合。稀疏 anchor 在时间上传播，而非每帧从零解码。

### 5.2 适配到你的框架

**你当前**：每帧独立 `model(coords, bev_map, batch_idxs)`，无跨帧 anchor 传播。

**适配策略**：

| 步骤 | 实现思路 | 涉及文件 |
|------|----------|----------|
| 1. 稀疏 query 池 | 将 SetTransformer 的 query 从「每体素 K 个」改为「全局 N_query 个可传播的 3D anchor」；或保留 per-voxel，但对**非空体素**做跨帧 warp | `models/transformer.py`、`models/geo_refiner.py` |
| 2. warp 模块 | 参考 `GaussianDecoderStream.warp_anchor`：用 `ego2global` 将上一帧 coords/query 变换到当前帧，超出范围用 prior 填充 | 新建 `models/anchor_warper.py` |
| 3. 推理循环 | 推理时维护 `history_anchor`，每帧 `warp → fuse with current` → 解码 → 渲染 | `train.py` 或单独 `inference.py` |

**最小侵入**：在 `train_step` 的 T>1 分支中，对 `frame_gs` 的组装逻辑加入「上一帧 warp 到当前帧」的 prior：将 t-1 帧的 dynamic 高斯用 ego2global warp 到 t 帧，作为 t 帧解码的 warm start（需要改动 `_decouple_frame_gs` 或 decoder 的输入）。

**参考代码**：
- `submodules/GaussianWorld/model/decoder/gaussian_decoder_stream.py`：`warp_anchor`、`prepare_anchor_prior`
- `submodules/GaussianWorld/model/segmentor/gaussian_segmentor_stream.py`：`history_anchor` 传递

---

## 六、方案 5：多模态扩散先验 (MuDG)

### 6.1 MuDG 核心机制

MuDG 用 **DynamiCrafter** 类扩散模型，以 LiDAR + RGB + 几何为条件，前馈生成新视角图像，再与 3DGS 渲染对齐。

### 6.2 适配到你的框架

**你的任务**：Occ → 几何 → 渲染，**无 RGB 生成**（Phase 1 冻结 RGB）。MuDG 的扩散分支主要解决「纹理细节」，与你当前的几何/语义重心不完全一致。

**适配建议**：
- **短期**：不接入 MuDG，专注几何与语义
- **长期**：若要做「从 Occ 生成带纹理的 NVS」，可把 MuDG 的 `lvdm/` 作为条件扩散模块，以你的 `pred_semantic`、`pred_depth` 为条件，生成 RGB 细节

---

## 七、方案 6：门控时域特征融合 (GTFF) — ST-GS

### 7.1 文献机制

ST-GS 的 GTFF 评估历史几何特征与当前视角的对齐关系，抑制不对齐的过时特征，减轻动态物体重影。

### 7.2 适配到你的框架

**你已有**：`_dynamic_temporal_consistency_loss`（Chamfer warp）、`_scene_flow_regularization`（per-class centroid）、`dynamic-only aux pass`。这些已提供时序约束。

**GTFF 风格扩展**：在 `_assemble_scene_for_render` 中，对**非 target 帧**的静态 GS 引入「门控」：根据与 target 帧的几何对齐程度（如 Chamfer 距离）调制 `alpha_t` 或直接 mask 掉严重不对齐的 GS。这等价于轻量 GTFF。

**实现**：在 `temporal_opacity_decay` 中增加对齐项：`alpha_t *= gate(align_score)`，`align_score` 可由 warp 后的 Chamfer 或特征相似度得到。

---

## 八、方案 7：BEV 代价体流向解耦 (ALOcc)

### 8.1 ALOcc 核心机制

ALOcc 将体积特征压缩为 BEV，在 BEV 上做跨帧余弦相似度 cost volume，预测体素流（Occupancy Flow）。

### 8.2 适配到你的框架

**你当前**：Occ 为输入真值，非预测。若要做「从图像预测 Occ + Flow」，ALOcc 的 BEV cost volume 可作参考。

**适配场景**：若未来改为「图像 → Occ 预测 → 高斯」pipeline，可在 Occ 预测头后加 ALOcc 风格的 flow 头，用 BEV cost volume 预测 flow，再用于动态高斯的 warp。

**参考**：`submodules/ALOcc`（若 clone 成功）的 `mmdet3d/` 下 flow 相关模块；或 `submodules/SUGOcc/.../ViewTransformerLSSBEVDepth.py` 的 `_generate_cost_volume`。

---

## 九、适配优先级建议

| 优先级 | 方案 | 收益 | 实现难度 | 建议 |
|--------|------|------|----------|------|
| 1 | 表面体素筛选（HyRF 简化） | 减少 50%+ Transformer 计算 | 低 | 立即做 |
| 2 | Anchor warp（GaussianWorld） | 流式推理、时序一致 | 中 | T>1 时优先 |
| 3 | u/v 形状调制（QuadricFormer 简化） | 锐利几何 | 低 | 可选 |
| 4 | 泊松 Occ 聚合 | 梯度稳定 | 中 | Ablation |
| 5 | 神经场残差（HyRF 完整） | 模型压缩 | 高 | 后期 |
| 6 | Superquadric 完整替换 | 原语效率 | 高 | 需自定义渲染 |
| 7 | MuDG 扩散 | 纹理增强 | 高 | 若做 RGB 生成 |
| 8 | ALOcc BEV flow | Occ 预测场景 | 中 | 架构升级时 |

---

## 十、快速落地：表面体素筛选

**最小改动**：在 `GeoRefiner.forward` 中，若 `voxel_types` 可用，则 `decode_mask = (voxel_types == 2) | (voxel_types == 1)`，仅对表面/边界体素解码。需要 `classify_surface_voxels` 或类似逻辑产出 `voxel_types`。

**代码位置**：`models/geo_refiner.py` 的 `decode_mask` 分支；`datasets/voxel_dataset.py` 或 `utils/aggregator.py` 中的体素分类。

---

*文档版本：2025-02-28*
