# GS Render 模块完整文档

> 基于 Occ3D / WorldSplat 的 3D Gaussian Splatting 渲染训练模块
> 融合 DGGT 寿命衰减与天空球背景

---

## 目录

1. [模块架构](#一模块架构)
2. [核心原理](#二核心原理)
3. [训练流程](#三训练流程)
4. [训练日志系统](#四训练日志系统)
5. [语义类别定义](#五语义类别定义)
6. [数据流验证](#六数据流验证)
7. [使用示例](#七使用示例)
8. [功能完整性检查](#八功能完整性检查)
9. [训练自检与排雷](#九训练自检与排雷)
10. [单场景过拟合检查](#十单场景过拟合检查)

---

## 一、模块架构

### 1.1 目录结构

```
video_gen/gs_render/
├── train.py                  # 训练入口（DDP + 全精度 + Lifespan 正则）
├── train_single_scene.py     # 单场景过拟合训练脚本
├── run_monitor.py            # 对比试验脚本（固定场景 + EMA 推理）
├── inference.py              # 推理入口
├── model_wrapper.py          # 模型封装：GaussianNetwork + SkyGaussian + 渲染
│
├── dataset/                  # 数据加载
│   ├── dataset.py            # GuassianDataset：nuScenes + 预渲染 semantic/depth
│   └── builder.py            # VIDEOGEN_DATASET 注册
│
├── gaussian_model/           # 高斯预测与工具
│   ├── gaussian_network.py   # 预测 rot/scale/opacity/SH + lifespan + global_feat
│   ├── sky.py                # SkyGaussian：大球体天空背景
│   ├── extractor.py          # UnetExtractor 编码器
│   ├── utils.py              # depth2pc, rotate_sh, focal2fov, getProjectionMatrix
│   ├── GaussianRender.py     # 渲染工具函数
│   ├── gaussian_renderer/    # 底层光栅化封装
│   │   ├── __init__.py       # render, render_semantic_depth
│   │   └── render_utils.py   # 渲染工具函数
│   └── render_eval_*.py     # 条件渲染评估脚本
│
├── diff-gaussian-rasterization/  # 可微光栅化 CUDA 扩展
│
├── geometry/                 # 几何与射线
│   ├── geometry_util.py      # get_plucker_rays
│   ├── pose_utils.py        # 位姿工具函数
│   ├── pose.py              # Pose, ViewRendering
│   ├── quaternion.py        # 四元数工具
│   └── point_transform.py   # 点云变换
│
├── map/                      # 语义与场景聚合
│   ├── semantic_config.py    # 语义配置（20类 + BEV扩展）
│   └── global_mapper.py      # DifferentiableSceneAggregator（训练）+ GlobalSceneAggregator（推理/地图）
│
├── train_utils/              # 训练工具模块（统一管理）
│   ├── __init__.py          # 统一导出接口
│   ├── run_log.py           # 统一日志管理（启动信息、格式化、checkpoint日志）
│   ├── jsonl_log.py         # JSONL 格式日志（用于自动画曲线）
│   ├── stats_collector.py   # 统计信息收集（render_alpha、opacity、valid_ratio）
│   ├── metrics.py           # 指标计算（L1/PSNR/SSIM/LPIPS）
│   └── plot_utils.py        # TensorBoard 日志
│
├── losses/                   # 损失函数
│   ├── multi_cam_loss.py     # L1 + SSIM + LPIPS + 边缘平滑（多视角）
│   ├── single_cam_loss.py    # 单视角损失
│   ├── base_loss.py         # 基础损失函数
│   └── loss_util.py         # compute_ssim_loss 等工具函数
│
├── condition_embed.py        # Weather/Daytime CLIP 文本嵌入生成
├── semantic_embed.py         # 语义类别 CLIP 文本嵌入生成
│
├── README.md                 # 快速入门指南
├── GS_RENDER_DOCUMENTATION.md  # 完整文档（本文档）
└── REFACTORING_SUMMARY.md   # 重构总结
```

### 1.2 核心文件功能

| 文件 | 功能 |
|------|------|
| **train.py** | 训练入口：DDP 初始化、数据加载、Stage1ModelWrapper、损失计算、`compute_lifespan_loss`、EMA、Checkpoint |
| **train_single_scene.py** | 单场景过拟合训练脚本（用于 sanity check） |
| **run_monitor.py** | 对比试验脚本：固定场景 + EMA 推理、保存 GT/render/diff |
| **model_wrapper.py** | 模型封装：组装 GaussianNetwork + SkyGaussian；`depth2pc` 反投影；`map_to_points` 聚合；逐 view 渲染 |
| **gaussian_network.py** | 核心网络：语义 embedding + depth + Plucker rays → UnetExtractor → rot/scale/opacity/sh/lifespan/global_feat |
| **sky.py** | 天空背景：`fibonacci_sphere` 单位球、radius=200；MLP 从 global_feat 生成天空 SH |
| **global_mapper.py** | 场景聚合：`DifferentiableSceneAggregator`（训练时多帧融合）；`GlobalSceneAggregator`（推理时地图构建） |
| **train_utils/run_log.py** | 统一日志管理：启动信息记录、训练步骤格式化、checkpoint 日志 |
| **train_utils/jsonl_log.py** | JSONL 格式日志：每步一行 JSON，便于自动画曲线 |
| **train_utils/stats_collector.py** | 统计信息收集：render_alpha、opacity、valid_ratio 等关键指标 |
| **train_utils/metrics.py** | 指标计算：L1/PSNR/SSIM/LPIPS |
| **train_utils/plot_utils.py** | TensorBoard 日志：统一管理 TensorBoard 记录 |

---

## 二、核心原理

### 2.1 网络架构

```
输入：
├── semantic: [B, V, H, W] Long        语义标签图
├── depth: [B, V, 1, H, W] Float32     归一化深度 [0,1]
├── intrinsics: [B, V, 3, 3]           相机内参
├── c2e/e2c: [B, V, 4, 4]              Camera↔Ego 变换
└── ego2global: [B, 4, 4]              Ego→Global 变换

GaussianNetwork：
├── 语义 Embedding: [BV, H, W] → [BV, C_sem, H, W]
├── Plucker 射线: K + c2e → [BV, 6, H, W]
├── UnetExtractor: 多尺度特征提取
└── 各 Head 输出：
    ├── rot_map: [BV, 4, H, W]         四元数旋转
    ├── scale_map: [BV, 3, H, W]       椭球缩放
    ├── opacity_map: [BV, 1, H, W]     不透明度
    ├── sh_map: [BV, D_sh, H, W]       球谐系数（颜色）
    ├── lifespan_map: [BV, 1, H, W]    寿命参数（DGGT）
    └── global_feat: [BV, 128]         全局特征（天空生成）

depth2pc (深度反投影)：
├── depth * max_depth → 真实深度（米）
└── 内参逆变换 + c2e 变换 → xyz [BV, H*W, 3]

输出：
├── xyz: [B, N, 3]           3D 点云坐标
├── rot/scale/opacity/sh     点云属性
├── semantic: [B, N]         语义标签
├── dynamic_mask: [B, N]     动静掩码
├── lifespan: [B, N]         寿命参数
└── render_images: [B, V, 3, H, W]  渲染图像
```

### 2.2 DGGT 寿命衰减机制

```python
def alpha_t(t, t0, alpha, gamma0, gamma1=0.1):
    """
    DGGT 式时序衰减：静态点根据观测时间衰减透明度
    
    t: 当前时间步
    t0: 点的初始观测时间
    alpha: 初始不透明度
    gamma0: 寿命参数（网络预测）
    gamma1: 衰减下限
    
    公式：alpha_t = alpha * exp(sigma * (t - t0)^2)
    其中：sigma = log(gamma1) / (gamma0^2 + eps)
    
    效果：gamma0 越大，衰减越慢（寿命越长）
    """
    sigma = log(gamma1) / (gamma0**2 + 1e-6)
    decay = exp(sigma * (t - t0)**2)
    return alpha * decay
```

### 2.3 WorldSplat 场景组装

```
G_4D = GlobalStatic ∪ (G_t ⊙ M_t)

其中：
- GlobalStatic: 历史静态点（World 坐标系）
- G_t: 当前帧所有点（Ego 坐标系）
- M_t: 动态掩码
- ⊙: 按掩码筛选
- ∪: 合并
```

### 2.4 Loss 模块

`MultiCamLoss`（`losses/multi_cam_loss.py`）对 `gt_image` 与 `render_images` 做直接监督：

```
L_total = λ_l1·L1 + λ_ssim·SSIM + λ_lpips·LPIPS + λ_smooth·Smooth
```

| 损失 | 默认权重 | 说明 |
|------|----------|------|
| L1 | 0.8 | 像素级绝对误差 |
| SSIM | 0.2 | 结构相似性 `(1-SSIM)/2` |
| LPIPS | 0.05 | VGG 感知损失（warmup 后生效） |
| Smooth | 0.01 | 边缘引导深度平滑 |

输入：`inputs['gt_image']`、`outputs['render_images']` / `render_depths`，维度 `[B, 6, 3, H, W]` 或 `[T, V, ...]`（T 视为 batch）。

---

## 三、训练流程

### 3.1 训练流程图（B=4, T=4, V=6）

```
Dataset (CPU)
│ semantic: Long [T, V, H, W]
│ depth: Float32 [T, V, 1, H, W]
│ gt_image: Float32 [T, V, 3, H, W]
↓ Dataloader batch + move_to_device
GPU [B, T, V, ...]
↓
步骤 1: 按时间 t 批量跑网络（T 次 model() 调用）
│ for t in range(T):
│   inputs_t = batch[:, t]  # [B, V, ...]
│   out_t = model(inputs_t)  # 网络 batch = B*V = 24
│
│ Model Forward：
│ ├─ Flatten: [B, V, ...] → [BV, ...]
│ ├─ Network → rot/scale/opacity/sh/lifespan
│ ├─ depth2pc() → xyz [BV, H*W, 3]  ⭐ 强制 Float32
│ └─ map_to_points() → [B, N, ...]
↓
步骤 2-5: 按样本 b 串行处理
│ for b in range(B):
│ ├─ pad_sequence_outputs → [T, max_N, ...]
│ ├─ aggregator.aggregate_and_distribute()  ⭐ 坐标变换强制 Float32
│ │   ├─ 静态点收集 → Global 坐标系
│ │   ├─ alpha_t() 寿命衰减
│ │   └─ 分发回各帧 Ego 坐标系
│ ├─ render_from_points()  ⭐ 渲染输入强制 Float32
│ └─ loss_fn()
↓
Backward / Optimizer Step
│ total_loss.backward()
│ optimizer.step()
│ scheduler.step()
│ update_ema()
```

### 3.2 数值精度策略

**训练模式**: 全精度 Float32（无 autocast/GradScaler）

| 环节 | 精度策略 | 原因 |
|------|---------|------|
| **depth2pc** | 强制 `.float()` | 深度反投影涉及矩阵乘法，累积误差敏感 |
| **aggregator** | 强制 `.float()` | Ego↔Global 多帧变换，误差累积显著 |
| **render** | 强制 `.to(ref_dtype)` | CUDA kernel 通常只支持 float32 |
| **lifespan_loss** | 强制 `.float()` | `1/(gamma+eps)` 在 fp16 下易溢出 |

### 3.3 显存预估（80GB 环境）

| 配置 | 显存占用 |
|------|---------|
| B=4, T=4, V=6 | ~25-35 GB |
| B=4, T=8, V=6 | ~40-50 GB |
| B=4, T=12, V=6 | ~55-65 GB |

---

## 四、训练日志系统

### 4.1 目录结构

```
log_dir/
├── log.txt              # 人读：启动信息 + 每 step block + 异常
├── metrics.jsonl        # 可选：机器读（JSONL 格式，用于自动画曲线）
├── checkpoints/         # 完整 checkpoint（模型+优化器+调度器+EMA）
├── weights/             # 仅模型权重
└── debug/               # Debug hook 输出（gt/render/diff + 点云）
```

### 4.2 模块说明

**`train_utils/run_log.py`**：统一日志管理
- `log_once()`：记录启动信息（命令行、参数、系统信息、Git commit）
- `format_block()`：格式化训练日志块（三段式：loss / metrics / stat）
- `log_step()`：写入 log.txt
- `log_checkpoint()`：记录 checkpoint 保存信息

**`train_utils/jsonl_log.py`**：JSONL 格式日志（可选）
- 每步记录为一行 JSON（便于自动画曲线/回归对比）
- 包含时间戳、step、epoch、lr、所有 scalars

**`train_utils/stats_collector.py`**：统计信息收集
- 收集 render_alpha 统计（判断画面是否"消失"）
- 收集 opacity 统计（判断点云不透明度）
- 收集有效点比例（判断 mask 是否正常）

**`train_utils/metrics.py`**：指标计算
- `MetricComputer`：计算 L1/PSNR/SSIM/LPIPS

**`train_utils/plot_utils.py`**：TensorBoard 日志
- `TensorboardLogger`：统一管理 TensorBoard 记录

### 4.3 记录内容

**启动时**（只写一次，写进 log.txt）：
- 完整命令行（`sys.argv`）
- 所有参数（`vars(args)`）
- 系统信息（hostname、CUDA 版本、GPU 名称）
- Git commit（如果可用）
- 训练配置（world_size、rank、seed、mixed_precision）

**每 `log_interval` step**（终端 + log.txt + TB + jsonl）：
- Loss 项：`loss/total`, `loss/l1`, `loss/lpips`, `loss/ssim`, `loss/sky_alpha`, `loss/smooth`, `loss/lifespan`
- Metrics 项：`metrics/psnr`, `metrics/ssim`, `metrics/lpips`, `metrics/l1`
- Stat 项：`stat/render_alpha_mean`, `stat/opacity_mean_all`, `stat/valid_ratio` 等

**每 `save_ckpt` step**：
- 保存 checkpoint 和 weights
- 记录 checkpoint 路径、step、epoch、loss

**每 `debug_hook_interval` step**：
- GT 图像、渲染图像、差异图像、点云（.pt 格式）

### 4.4 使用示例

```python
from train_utils import RunLogger, JsonlLogger, collect_step_stats

# 初始化
run_logger = RunLogger(logger=logger, rank=rank, log_dir=log_dir)
jsonl_logger = JsonlLogger(path=os.path.join(log_dir, "metrics.jsonl"), enabled=(rank == 0))
run_logger.log_once(args)

# 训练循环中
step_stats = collect_step_stats(outputs, batch, aligned_outputs, device)
loss_dict.update(step_stats)

block = run_logger.format_block(epoch, step, lr, T, loss_dict)
run_logger.log_step(block)
jsonl_logger.write(step, epoch, lr, loss_dict)
```

---

## 五、语义类别定义

### 4.1 基础语义类别（0-19）

| ID | 英文名称 | 中文名称 | 类型 |
|----|---------|---------|------|
| 0 | noise | 噪声/其他 | 静态 |
| 1 | barrier | 障碍物 | 静态 |
| 2 | bicycle | 自行车 | **动态** |
| 3 | bus | 公交车 | **动态** |
| 4 | car | 汽车 | **动态** |
| 5 | construction_vehicle | 工程车辆 | **动态** |
| 6 | motorcycle | 摩托车 | **动态** |
| 7 | pedestrian | 行人 | **动态** |
| 8 | traffic_cone | 交通锥 | 静态 |
| 9 | trailer | 拖车 | **动态** |
| 10 | truck | 卡车 | **动态** |
| 11 | driveable_surface | 可行驶路面 | 静态 |
| 12 | other_flat | 其他平坦区域 | 静态 |
| 13 | sidewalk | 人行道 | 静态 |
| 14 | terrain | 地形 | 静态 |
| 15 | manmade | 人造物 | 静态 |
| 16 | vegetation | 植被 | 静态 |
| 17 | empty | 空体素 | 静态 |
| 18 | ped_crossing | 人行横道 | 静态（BEV扩展）|
| 19 | road_divider | 道路分隔线 | 静态（BEV扩展）|

**动态物体 ID**: `{2, 3, 4, 5, 6, 7, 9, 10}`

### 4.2 BEV Layout 映射

BEV Layout 提供精细的地面语义，通过 `replace_occ_grid_with_bev` 融合到 3D Occupancy：

| BEV 索引 | BEV 类别 | → Occ ID | 说明 |
|---------|---------|----------|------|
| 1 | ped_crossing | 17/18 | 人行横道 |
| 5 | road_divider | 18/19 | 道路分隔线 |
| 6 | lane_divider | 19 | 车道分隔线 |

### 4.3 序号 0 / 17 与动态类

- **17 → 0**：空体素（empty）统一映射为噪声（noise），便于后续过滤。
- **0 过滤**：噪声（0）在渲染与 lifespan 等逻辑中通过 `valid_points_mask` 或 `!= 0` 掩码排除，不参与渲染。
- **动态类 ID**：`{2,3,4,5,6,7,9,10}`（bicycle, bus, car, construction_vehicle, motorcycle, pedestrian, trailer, truck），在聚合时剔除；其余为静态。

---

## 六、数据流验证

### 5.1 完整数据流

```
PKL 文件 (2Hz)
    ↓ Dataset._load_infos()  [注入 scene_name]
Dataset.__getitem__()
    ↓ 返回 {token, scene_name, semantic, depth, gt_image, ...}
DataLoader batch
    ↓
ModelWrapper.forward()
    ↓ 输出 {xyz, rot, scale, opacity, sh, semantic, dynamic_mask, token, scene_name}
GlobalMapper.process_and_save()
    ↓ 保存 scene_name/token/gaussian_*.ply|pt
```

### 5.2 字段透传验证

| 节点 | token | scene_name | 状态 |
|------|-------|------------|------|
| Dataset._load_infos | 从 PKL 读取 | 从外层 key 注入 | ✅ |
| Dataset.__getitem__ | 返回 | 返回 | ✅ |
| ModelWrapper.forward | `.get()` 透传 | `.get()` 透传 | ✅ |
| GlobalMapper | 构建文件路径 | 构建文件路径 | ✅ |

---

## 七、使用示例

### 6.1 训练阶段：保存单帧数据

```python
from gs_render.map import GlobalSceneAggregator

aggregator = GlobalSceneAggregator(device='cpu')
output_root = "./output/gs_frames"

for batch in dataloader:
    outputs = model(batch)
    
    for b in range(batch_size):
        single_frame_info = {
            'token': batch['token'][b],
            'scene_name': batch['scene_name'][b],
        }
        
        aggregator.process_and_save(
            outputs={k: v[b:b+1] for k, v in outputs.items() if isinstance(v, torch.Tensor)},
            ego2global=batch['ego2global'][b],
            frame_info=single_frame_info,
            output_root=output_root,
            save_full_ply=True,
            save_static_pt=True
        )
```

**生成目录结构**：
```
output/gs_frames/
├── scene-0103/
│   ├── token_xxxxx/
│   │   ├── gaussian_full.ply      # Ego 坐标系完整场景
│   │   └── gaussian_static.pt     # World 坐标系静态数据
```

### 6.2 地图构建阶段：聚合多帧

```python
import glob
from gs_render.map import GlobalSceneAggregator

aggregator = GlobalSceneAggregator(device='cuda')

# 加载所有静态 PT 文件
pt_files = sorted(glob.glob("./output/gs_frames/**/gaussian_static.pt", recursive=True))

# 聚合（加载各帧 PT 并编译）
aggregator.load_and_aggregate(pt_files)

# 导出全局地图
aggregator.save_ply("./output/global_map.ply", color_mode='appearance')
```

### 6.3 渲染阶段：WorldSplat 组装

```python
# 预加载全局静态地图
aggregator.load_and_aggregate(pt_files)

for frame_info in test_frames:
    outputs = model(prepare_inputs(frame_info))
    ego2global = build_ego2global(frame_info)
    
    # WorldSplat 组装：G_4D = GlobalStatic ∪ (G_t ⊙ M_t)
    scene_4d = aggregator.assemble_4d_scene(
        current_outputs=outputs,
        ego2global=ego2global,
        include_dynamic=True  # 包含动态物体
    )
    
    # scene_4d 包含：xyz, rot, scale, opacity, sh, semantic, dynamic_mask
    rendered_image = render_scene(scene_4d, camera_params)
```

### 6.4 基于语义的编辑

```python
# 只渲染道路
road_mask = scene_4d['semantic'] == 11  # drivable_surface
filtered_scene = {k: v[road_mask] for k, v in scene_4d.items()}

# 移除所有动态物体
static_only = {k: v[~scene_4d['dynamic_mask']] for k, v in scene_4d.items()}
```

---

## 八、功能完整性检查

### 7.1 核心功能检查表

| 功能 | 实现位置 | 状态 |
|------|----------|------|
| **双重保存** (PLY + PT) | `process_and_save()` | ✅ |
| **地图聚合** | `load_and_aggregate()` | ✅ |
| **WorldSplat 组装** | `assemble_4d_scene()` | ✅ |
| **语义信息保存** | PLY scalar field + PT dict | ✅ |
| **DGGT 寿命衰减** | `alpha_t()` | ✅ |
| **多帧时序聚合** | `DifferentiableSceneAggregator` | ✅ |

### 7.2 数据格式验证

**gaussian_full.ply (Ego 坐标系)**：
```
包含字段：xyz, rot, scale, opacity, RGB, semantic, is_dynamic
```

**gaussian_static.pt (World 坐标系)**：
```python
{
    'xyz': Tensor [N, 3],
    'rot': Tensor [N, 4],
    'scale': Tensor [N, 3],
    'opacity': Tensor [N, 1],
    'sh': Tensor [N, D_sh, 3],
    'semantic': Tensor [N],
    'dynamic_mask': Tensor [N],
    'token': str,
    'scene_name': str
}
```

### 7.3 训练精度检查

| 环节 | dtype | 强制策略 | 状态 |
|------|-------|---------|------|
| Dataset 输出 | Long/Float32 | - | ✅ |
| depth2pc | Float32 | `.float()` | ✅ |
| aggregator | Float32 | `.float()` | ✅ |
| render | Float32 | `.to(ref_dtype)` | ✅ |
| lifespan_loss | Float32 | `.float()` | ✅ |

---

## 九、训练自检与排雷

### 8.1 排雷清单

| 类别 | 检查项 | 状态 |
|------|--------|------|
| **Shape/Layout** | render 与 GT 均为 `[T, V, C, H, W]`；pad 经 `valid_points_mask` 全链路排除 | ✅ |
| **坐标系** | `ego2global` 右乘；`e2c`/`c2e` 与 depth 定义一致 | ✅ |
| **正则** | sky_alpha 仅惩罚 fg；lifespan 仅静态点；bg 阈值 0.98 | ✅ |
| **数值** | alpha/depth clamp；lifespan 用 `.float()`+eps；AMP 已移除 | ✅ |

### 8.2 环境与训练设置

- **AMP**：已移除，全精度 Float32。
- **DDP**：`DistributedSampler`、`set_epoch`、`find_unused_parameters=True` 已配置。
- **关键位置**：聚合与坐标变换见 `global_mapper.DifferentiableSceneAggregator`；pad 与 lifespan 见 `train.pad_sequence_outputs` / `compute_lifespan_loss_from_outputs`。

### 8.3 建议（可选）

1. **multi_cam_loss**：注释中 `[B, V, ...]` 与 train 传入的 `[T, V, ...]` 等价（T 为 batch 维），可统一注明。
2. **find_unused_parameters**：训练稳定后可尝试 `False` 以提升性能。

---

## 十、单场景过拟合检查

### 10.1 目的

建议先训单个场景（甚至是 1 个场景的 1 小段帧）来做 sanity check，目的不是追求泛化，而是验证：

- 架构 + 渲染 + loss 的梯度是对的
- 不会出现"前景透明塌缩 / sky 吃掉监督 / 深度尺度错"等结构性问题
- 优化设置（LR、warmup、loss 权重）在最简单条件下能把 PSNR/L1 明显拉上去

### 10.2 怎么做最有效（按优先级）

**1）数据：固定一个 scene + 固定一小段帧**
- 先 **T=1~2**，**V=1** 起步最稳
- 只采样这个 scene 的若干帧，循环喂（等价于 overfit）

**2）训练：先"关掉逃逸通道"**
- 先不混合 sky（或把 `lambda_sky_alpha=0`，甚至直接用纯前景 render 监督）
- LPIPS 可以先关或很小（先让 L1/SSIM 把结构拉起来）
- 如果有 `fg_alpha > 0.1` 的硬阈值深度混合，先改成软混合（可导）

**3）监控：用 3 个指标判断"闭环是不是能学"**
- `train/psnr`：几百步内应该明显上升
- `render_alpha_mean`（只看有效像素/有效点）：不应该一路掉到接近 0
- 可视化：render vs GT（能肉眼看到结构越来越像）

### 10.3 期待的结果

- **能训上**：单场景 PSNR 快速上升，loss 下去，画面越来越像 GT
- **训不上**：loss 不动/画面不变，或者出现透明塌缩（alpha/opacity 越来越小）

如果单场景都训不上，那就几乎确定是：
- 深度/sky mask 尺度或阈值错
- padding 统计/valid mask 逻辑错
- scale/opacity 范围限制太强
- sky 分支太强导致前景学不到

---

## 附录：依赖与安装

### 安装 CUDA 扩展

```bash
cd diff-gaussian-rasterization
pip install ./
```

### 训练命令示例

```bash
torchrun --nproc_per_node=4 train.py \
    --data_root /path/to/nuscenes \
    --info_pkl /path/to/pkl \
    --render_output_path /path/to/rendered \
    --results_dir ./output \
    --batch_size 4 \
    --return_len 4
```

---
