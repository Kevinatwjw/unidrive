### `GS_Scene/tools`

该目录存放与训练/推理主代码解耦的数据预处理脚本。

### `preprocess_occ_visible_masks.py`

**用途**：离线生成 `occ_visible_mask`（0/1 二值，原始相机分辨率默认 \(900\times1600\)），用于训练时 **gate 掉 Occ 无法解释的像素监督**，避免 RGB/伪深度/语义监督在“Occ 缺物体”或“超出 \([-40,40]\) m 建模范围”的区域污染梯度。

**当前实现特点**：
- 不是只投体素中心点，而是把每个 `0.4m` 体素当作一个小立方体，投影其 8 个角点并光栅化 2D 凸包 footprint。
- 结合简化 z-buffer，仅保留每个像素上接近最近表面的 voxel footprint，避免远处/内部体素把 mask 无意义地点亮。
- 因此它更接近“Occ 在原图上真正可见且应负责监督的区域”，而不是简单的稀疏点投影。

**输出结构（按视角独立）**：

```
<out_root>/
  CAM_FRONT/
    <base_name>.npz        # key: mask, dtype: uint8, shape: [900,1600]
  CAM_FRONT_RIGHT/
  ...
```

其中 `base_name` 来自 NuScenes `cams[cam]["data_path"]` 的文件名（不含扩展名），与 `VoxelDataset` 现有 2D 监督文件命名方式一致。

**推荐用法（逐视角生成，方便逐文件夹上传 HuggingFace）**：

```bash
export TORCH_CUDA_ARCH_LIST="8.6"
export MAX_JOBS=8
python GS_Scene/tools/preprocess_occ_visible_masks_3dgs.py \
  --info_pkls /home/kevin/Uniscene/data/nuscenes_infos_train_temporal_v3_scene.pkl /home/kevin/Uniscene/data/nuscenes_infos_val_temporal_v3_scene.pkl \
  --occ_root /home/kevin/Uniscene/data/gts \
  --out_root /home/kevin/Uniscene/data/occ_visible_mask \
  --camera CAM_FRONT_Right \
  --alpha_thresh 0.01 \
  --device cuda:0
```

然后换 `--camera CAM_FRONT_RIGHT` 等逐个运行。

**参数说明**：
- `--surface_only`：只投影表面体素（强烈建议，mask 更干净、速度更快）。
- `--dilate`：投影后做轻微膨胀以填补体素离散孔洞（默认 1 像素）。
- `--zbuf_delta`：简化 z-buffer 可见性（默认 0.6m），可设为 `<0` 关闭。
- `--overwrite`：覆盖已存在的输出（默认会跳过已生成文件，便于断点续跑）。

### `preprocess_occ_visible_masks_3dgs.py`

**用途**：使用 **3DGS rasterizer 的 `render_alpha`** 导出 `occ_visible_mask`（0/1 二值，默认原始相机分辨率 \(900\times1600\)）。该脚本刻意贴近原始 `render_eval_condition_gt.py` 的逻辑：**所有非空体素都参与渲染**，`opacity=1`，`scale=voxel_size/2`，最终通过 `alpha` 阈值得到 mask。

**输出结构**同上：`<out_root>/CAM_XXX/<base_name>.npz`（key=`mask`，uint8，0/1）。

**推荐用法（逐视角）**：

```bash
python GS_Scene/tools/preprocess_occ_visible_masks_3dgs.py \
  --info_pkls /home/kevin/Uniscene/data/nuscenes_infos_train_temporal_v3_scene.pkl /home/kevin/Uniscene/data/nuscenes_infos_val_temporal_v3_scene.pkl \
  --occ_root /home/kevin/Uniscene/data/gts \
  --out_root /home/kevin/Uniscene/data/occ_visible_mask \
  --camera CAM_BACK_LEFT \
  --alpha_thresh 0.01 \
  --device cuda:0
```

### `export_metric3d_annos_from_nuscenes_pkl.py`

**用途**：从本项目使用的 nuScenes `infos_*.pkl`（scene -> frames）导出 Metric3D 推理所需的 `annos.json`（仅包含 `rgb` 路径和 `cam_in=[fx,fy,cx,cy]`）。

**示例（合并 train+val，导出 6cam）**：

```bash
python GS_Scene/tools/export_metric3d_annos_from_nuscenes_pkl.py \
  --info_pkls data/nuscenes_infos_train_temporal_v3_scene.pkl data/nuscenes_infos_val_temporal_v3_scene.pkl \
  --out_json data/metric3d_nuscenes_trainval_6cam.json \
  --deduplicate \
  --abs_paths
```

**常用参数**：
- `--deduplicate`：按 `rgb` 路径去重（合并多个 pkl 时推荐开启）。
- `--abs_paths`：把 `rgb` 写成绝对路径，避免工作目录不同导致找不到图片。

