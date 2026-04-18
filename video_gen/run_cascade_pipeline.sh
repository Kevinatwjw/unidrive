#!/bin/bash
# =============================================================================
# 完整级联管线：OCC 生成 → 条件渲染 → 扩散 RGB → 桥接 → DGGT 训练
# =============================================================================
#
# 用法：
#   bash run_cascade_pipeline.sh [--stage N]  # 从第 N 步开始（默认从 0）
#
# 前提：
#   - occupancy_gen 环境已配置，OCC DiT + VAE 权重已下载
#   - video_gen 环境已配置，扩散模型权重已下载
#   - dggt 环境已配置，VGGT 预训练权重已下载
#
# =============================================================================

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_ROOT"

# ---- 路径配置（按你的实际数据路径修改） ----
NUSCENES_ROOT="./data/nuscenes"
PKL_PATH="./data/nuscenes_mmdet3d-12Hz/nuscenes_mini_advanced_12Hz_infos_val.pkl"
BEV_LAYOUT_PATH="./data/bev_layout/2hz_200_200_16"
SPLIT="val"

# Stage 1 输出
OCC_OUTPUT="./data/pipeline_output/gen_occ"

# Stage 2 输出
RENDER_OUTPUT="./data/pipeline_output/rendered_conditions"

# Stage 3 输出
DIFFUSION_OUTPUT="./data/pipeline_output/diffusion_rgb"

# Stage 4 输出（DGGT 场景目录）
DGGT_SCENE_DIR="./data/pipeline_output/dggt_scenes"

# DGGT 训练输出
DGGT_LOG_DIR="./data/pipeline_output/dggt_logs"

# 模型权重
OCC_DIT_CKPT="./occupancy_gen/ckpt/dit.pt"
OCC_VAE_CKPT="./occupancy_gen/ckpt/vae.pt"
DGGT_CKPT="./video_gen/dggt/pretrained/model_latest_waymo.pt"

# 起始阶段
START_STAGE="${1:-0}"

echo "============================================"
echo "  UniScene 级联管线"
echo "  项目根目录: ${PROJECT_ROOT}"
echo "  起始阶段: ${START_STAGE}"
echo "============================================"

# =============================================================================
# Stage 0: BEV Layout 生成（如果没有的话）
# =============================================================================
if [ "$START_STAGE" -le 0 ]; then
    echo ""
    echo ">>> Stage 0: 检查 BEV Layout..."
    if [ ! -d "$BEV_LAYOUT_PATH" ]; then
        echo "    BEV Layout 不存在，开始生成..."
        cd "$PROJECT_ROOT/occupancy_gen"
        python save_bev_layout.py \
            --save_root "$PROJECT_ROOT/$BEV_LAYOUT_PATH"
        cd "$PROJECT_ROOT"
        echo "    BEV Layout 生成完成: $BEV_LAYOUT_PATH"
    else
        echo "    BEV Layout 已存在，跳过"
    fi
fi

# =============================================================================
# Stage 1: OCC 生成
# =============================================================================
if [ "$START_STAGE" -le 1 ]; then
    echo ""
    echo ">>> Stage 1: OCC 生成 (eval_OccDiT.py)..."
    mkdir -p "$OCC_OUTPUT"
    cd "$PROJECT_ROOT/occupancy_gen"
    python eval_OccDiT.py \
        --ckpt "$PROJECT_ROOT/$OCC_DIT_CKPT" \
        --vae_ckpt "$PROJECT_ROOT/$OCC_VAE_CKPT" \
        --genocc_save_path "$PROJECT_ROOT/$OCC_OUTPUT" \
        --bev_path "$PROJECT_ROOT/$BEV_LAYOUT_PATH"
    cd "$PROJECT_ROOT"
    echo "    OCC 生成完成: $OCC_OUTPUT"
fi

# =============================================================================
# Stage 2: OCC → 6 视角 Depth + Semantic 渲染
# =============================================================================
if [ "$START_STAGE" -le 2 ]; then
    echo ""
    echo ">>> Stage 2: 条件渲染 (render_eval_condition_gussian.py)..."
    mkdir -p "$RENDER_OUTPUT"
    cd "$PROJECT_ROOT/video_gen"
    python gs_render/gaussian_model/render_eval_condition_gussian.py \
        --occ_path "$PROJECT_ROOT/$OCC_OUTPUT" \
        --layout_path "$PROJECT_ROOT/$BEV_LAYOUT_PATH" \
        --render_path "$PROJECT_ROOT/$RENDER_OUTPUT" \
        --train_pkl_path "$PROJECT_ROOT/$PKL_PATH" \
        --data_mode gen \
        --split "$SPLIT" \
        --vis
    cd "$PROJECT_ROOT"
    echo "    条件渲染完成: $RENDER_OUTPUT"
fi

# =============================================================================
# Stage 3: 扩散模型生成逼真 RGB
# =============================================================================
if [ "$START_STAGE" -le 3 ]; then
    echo ""
    echo ">>> Stage 3: 扩散 RGB 生成 (inference_video.py)..."
    mkdir -p "$DIFFUSION_OUTPUT"
    cd "$PROJECT_ROOT/video_gen"
    python inference_video.py \
        --occ_data_root "$PROJECT_ROOT/$RENDER_OUTPUT/$SPLIT" \
        --save "$PROJECT_ROOT/$DIFFUSION_OUTPUT" \
        --n_frames 8 \
        --n_rounds 1 \
        --height 256 \
        --width 512
    cd "$PROJECT_ROOT"
    echo "    扩散 RGB 生成完成: $DIFFUSION_OUTPUT"
fi

# =============================================================================
# Stage 4: 桥接 — 将扩散输出转为 DGGT 目录结构
# =============================================================================
if [ "$START_STAGE" -le 4 ]; then
    echo ""
    echo ">>> Stage 4: 桥接转换 (bridge_diffusion_to_dggt.py)..."
    mkdir -p "$DGGT_SCENE_DIR"
    cd "$PROJECT_ROOT/video_gen"
    python bridge_diffusion_to_dggt.py \
        --diffusion_image_dir "$PROJECT_ROOT/$DIFFUSION_OUTPUT/images" \
        --occ_render_dir "$PROJECT_ROOT/$RENDER_OUTPUT/$SPLIT" \
        --output_dir "$PROJECT_ROOT/$DGGT_SCENE_DIR" \
        --pkl_path "$PROJECT_ROOT/$PKL_PATH" \
        --split "$SPLIT" \
        --cam_name CAM_FRONT
    cd "$PROJECT_ROOT"
    echo "    桥接完成: $DGGT_SCENE_DIR"
fi

# =============================================================================
# Stage 5: DGGT 训练（使用扩散生成的图像）
# =============================================================================
if [ "$START_STAGE" -le 5 ]; then
    echo ""
    echo ">>> Stage 5: DGGT 训练 (train.py on diffusion images)..."
    mkdir -p "$DGGT_LOG_DIR"
    cd "$PROJECT_ROOT/video_gen/dggt"

    # 获取场景列表（目录中的所有 scene_id）
    SCENE_NAMES=$(ls "$PROJECT_ROOT/$DGGT_SCENE_DIR" | sort | head -50 | tr '\n' ' ')
    echo "    训练场景: $SCENE_NAMES"

    torchrun --nproc_per_node=1 train.py \
        --image_dir "$PROJECT_ROOT/$DGGT_SCENE_DIR" \
        --ckpt_path "$PROJECT_ROOT/$DGGT_CKPT" \
        --log_dir "$PROJECT_ROOT/$DGGT_LOG_DIR" \
        --sequence_length 4 \
        --max_epoch 5000 \
        --save_image 50 \
        --save_ckpt 500

    cd "$PROJECT_ROOT"
    echo "    DGGT 训练完成: $DGGT_LOG_DIR"
fi

echo ""
echo "============================================"
echo "  管线完成！"
echo "  DGGT 模型权重: ${DGGT_LOG_DIR}/ckpt/"
echo "  可用于 Free-drive 推理:"
echo "    cd video_gen/dggt"
echo "    python inference.py \\"
echo "        --image_dir ${DGGT_SCENE_DIR} \\"
echo "        --scene_names 000 001 002 \\"
echo "        --ckpt_path ${DGGT_LOG_DIR}/ckpt/model_latest.pt \\"
echo "        --mode 2"
echo "============================================"
