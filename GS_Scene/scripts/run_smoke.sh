#!/usr/bin/env bash
# -----------------------------------------------------------------------------
# 1-epoch smoke test：在每个阶段改动后用它检查核心指标是否退化。
# -----------------------------------------------------------------------------
# 期望指标（GPU 为 1×A100 80G 的参考值，实际以首次基线为准）：
#   * peak_mem_gib        <= 72
#   * loss_total_mean     <= <baseline> * 1.15
#   * val/psnr            >= <baseline> - 0.5
#   * val/gaussian_count_mean <= <baseline> * 1.20
# 超过 15% 波动即视为回归，建议 git revert 到上一个 commit。
# -----------------------------------------------------------------------------

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
CONFIG="${CONFIG:-$REPO_ROOT/GS_Scene/configs/base.yaml}"
LOG_DIR="${LOG_DIR:-$REPO_ROOT/GS_Scene/log/smoke_$(date +%Y%m%d_%H%M%S)}"

mkdir -p "$LOG_DIR"

cd "$REPO_ROOT/GS_Scene"

python train.py \
    --config "$CONFIG" \
    --epochs 1 \
    --val_every 1 \
    --val_max_batches 4 \
    --log_every 10 \
    --save_dir "$LOG_DIR/ckpt" \
    --result_dir "$LOG_DIR/results" \
    --tb_logdir "$LOG_DIR/tb" \
    2>&1 | tee "$LOG_DIR/smoke.log"

echo "====================================="
echo "Smoke log saved to: $LOG_DIR/smoke.log"
echo "Key metrics to check:"
grep -E "(peak_mem|loss/total|val/psnr|val/gaussian_count_mean)" "$LOG_DIR/smoke.log" \
    | tail -n 40 \
    | tee "$LOG_DIR/smoke_metrics.txt" || true
