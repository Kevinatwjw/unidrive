# BEV 保存文件说明（save_bev_layout.py）

本文档说明由 `save_bev_layout.py` 生成的 **单帧 BEV 布局文件** 的格式、内容和目录结构。

---

## 1. 单文件是什么

- **类型**：NumPy 压缩归档，扩展名为 `.npz`
- **命名**：`{scene_token}.npz`  
  - `scene_token` 来自 nuScenes 的 **当前帧 token**（每帧一个 token，不是整条 scene 的 token）
- **含义**：**某一时刻、某一帧** 的 BEV 语义栅格，以自车为中心的俯视图。

---

## 2. 文件里有什么信息

### 2.1 内容概览

| 项目 | 说明 |
|------|------|
| **唯一有效数据** | 一张 BEV 语义二值图 |
| **形状** | `(C, H, W)` = `(18, 200, 200)` |
| **数据类型** | `bool`（二值 mask） |
| **物理范围** | X: [-40m, 40m]，Y: [-40m, 40m]，分辨率 0.4m/格 |

### 2.2 如何从 .npz 里取出来

保存时有两种方式，读取时需对应：

**方式 A：命名键（推荐，`--use-named-key`）**

```python
data = np.load("path/to/{scene_token}.npz", allow_pickle=True)
bev_map = data["bev_map"]   # shape: (18, 200, 200), dtype: bool
```

**方式 B：未命名键（默认）**

```python
data = np.load("path/to/{scene_token}.npz", allow_pickle=True)
bev_map = data["arr_0"]    # 第一个也是唯一一个数组，同上
```

兼容写法示例：

```python
layout = np.load(path, allow_pickle=True)
bev_map = layout["bev_map"] if "bev_map" in layout else layout["arr_0"]
```

### 2.3 通道含义（18 通道）

BEV 图有 **18 个通道**，对应 **静态地图** 的 18 类（来自 `dataset/dataset.py` 的 `self.classes`）：

| 通道索引 | 类别名称 | 说明 |
|----------|----------|------|
| 0 | drivable_area* | 可行驶区域（road_segment + lane） |
| 1 | divider | 分隔带 |
| 2 | ped_crossing | 人行横道 |
| 3 | walkway | 人行道 |
| 4 | stop_line | 停止线 |
| 5 | carpark_area | 停车场 |
| 6 | road_divider | 道路分隔线 |
| 7 | lane_divider | 车道线 |
| 8 | road_block | 路障 |
| … | … | （其余为上述类别的细分或相关静态元素） |

- 每个通道是 **二值 mask**：1/True = 该位置属于该类，0/False = 不属于。
- 数据来源：nuScenes 的 **Vector Map**（`nuscenesMap`）按当前帧自车位姿裁切、栅格化到 200×200 网格。

**注意**：若 dataset 启用了 `object_classes`，`get_map_info` 内部会做动态物体投影（`_project_dynamic`），但 **最终写入 .npz 的仍是 `bevmap["gt_masks_bev"]`**，在现有配置下是 **18 通道静态 BEV**；若后续改为写入带动态的 `final_labels`，通道数可能增加（例如 18+10），需以实际 dataset 配置为准。

---

## 3. 目录与文件架构

### 3.1 目录结构

```
save_root (默认: ./data/bev_layout/2hz_200_200_16)
├── train/
│   ├── {token_1}.npz    # 训练集某帧
│   ├── {token_2}.npz
│   └── ...
└── val/
    ├── {token_a}.npz    # 验证集某帧
    ├── {token_b}.npz
    └── ...
```

- **train**：来自 `train_dataset_loader` 的每一帧一个 `{scene_token}.npz`
- **val**：来自 `val_dataset_loader` 的每一帧一个 `{scene_token}.npz`
- 每个 `.npz` 只含 **一帧** 的 BEV，**一个 scene_token 对应一个文件**（同一场景不同时刻会得到不同 token，因此会有多个文件）。

### 3.2 数据流（便于理解“一个文件是什么”）

1. **DataLoader** 出一个 batch：  
   `(input_occs, target_occs, metas, bevmaps)`  
   - `bevmaps`：`(B, T, C, H, W)` 或 `(B, C, H, W)`，经 `np.squeeze` 后变成 `(T, C, H, W)` 或 `(C, H, W)`
2. **按“帧”循环**：`scene_len = len(metas[0]["scene_token"])` 即当前 batch 里的帧数 T。
3. **按帧保存**：  
   - 第 `i` 帧的 token：`scene_token = metas[0]["scene_token"][i]`  
   - 第 `i` 帧的 BEV：`bevmap[i]`，形状 `(C, H, W)`  
   - 保存路径：`save_root/train 或 val/{scene_token}.npz`  
   - 内容：`np.savez(path, bev_map=bevmap[i])` 或 `np.savez(path, bevmap[i])`（未命名键）

因此：**1 个 .npz 文件 = 1 个 scene_token = 1 帧的 BEV 图 (18, 200, 200)**。

---

## 4. 小结表

| 项目 | 说明 |
|------|------|
| **单文件格式** | `.npz`，名称为 `{scene_token}.npz` |
| **单文件内容** | 一张 BEV 语义图，形状 `(18, 200, 200)`，dtype `bool` |
| **键名** | 推荐 `bev_map`（需加 `--use-named-key`），否则为 `arr_0` |
| **空间范围** | 以自车为中心，X/Y 各 ±40m，分辨率 0.4m |
| **通道含义** | 18 类静态地图（可行驶区域、分隔线、人行横道等） |
| **目录** | `save_root/train/` 与 `save_root/val/`，其下按 token 名存 .npz |

若你后续在 **video_gen/gs_render** 或 **voxel_dataset** 里读 BEV，按上述“单文件 = 一帧 BEV + 键名 bev_map/arr_0”对应即可。
