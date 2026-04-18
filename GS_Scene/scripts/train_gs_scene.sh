#!/usr/bin/env bash
set -euo pipefail

ROOT="/root/UniScene-Unified-Occupancy-centric-Driving-Scene-Generation"
SCENE_DIR="${ROOT}/GS_Scene"
BASE_CONFIG_PATH="${SCENE_DIR}/configs/base.yaml"
OVERRIDE_CONFIG_PATH="${SCENE_DIR}/configs/train_gs_scene.yaml"

export PYTHONPATH="${SCENE_DIR}:${PYTHONPATH:-}"
# Some environments set OMP_NUM_THREADS=0 by default, which breaks libgomp.
if [[ "${OMP_NUM_THREADS:-}" == "0" || -z "${OMP_NUM_THREADS:-}" ]]; then
  export OMP_NUM_THREADS=1
fi
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-max_split_size_mb:256,expandable_segments:True}"

cd "${SCENE_DIR}"

# ===========================================================================
# 用法示例
# ===========================================================================
#
# ---- 基础训练 ----
#   bash scripts/train_gs_scene.sh
#   bash scripts/train_gs_scene.sh --batch_size 2 --num_workers 12
#
# ---- 多帧稳定训练 ----
#   bash scripts/train_gs_scene.sh --set dataset.Tframe=4 --grad_accum 2
#
# ---- 快速验证探针 ----
#   bash scripts/train_gs_scene.sh --set trainer.epochs=1 --set trainer.val_max_batches=1
#
# ---- 断点续训（完整恢复） ----
#   bash scripts/train_gs_scene.sh \
#     --resume ckpt/GS_scene_new/latest.pth
#
# ---- 常用 override 覆盖 ----
#   bash scripts/train_gs_scene.sh \
#     --set dataset.Tframe=4 \
#     --set model.num_queries=24 \
#     --set trainer.epochs=20 \
#     --set trainer.val_max_batches=20 \
#     --batch_size 1 --grad_accum 2 --num_workers 12 \
#     --export_vis --export_ply --export_gif --use_checkpoint \
#     --resume ckpt/GS_scene_new/latest.pth \
#     --val_split train
#
# ===========================================================================

torchrun --nproc_per_node=1 train.py \
  --config "${BASE_CONFIG_PATH}" \
  --override "${OVERRIDE_CONFIG_PATH}" \
  "$@"
