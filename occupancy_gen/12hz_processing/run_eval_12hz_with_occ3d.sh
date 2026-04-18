#!/bin/bash

# --- 1. 环境配置 ---
# 确保在正确的目录下运行
cd /root/UniScene-Unified-Occupancy-centric-Driving-Scene-Generation
# 设置 PYTHONPATH 包含项目路径
export PYTHONPATH=$PYTHONPATH:$(pwd)/occupancy_gen

# 定义持久化日志路径（存放在数据盘，关机不丢失）
LOG_FILE="/root/autodl-tmp/render_run_log.txt"
STATUS_FILE="/root/autodl-tmp/task_status.txt"

echo "===== 任务开始: $(date) =====" > $STATUS_FILE

# --- 2. 执行渲染与评估任务 ---
# 使用 { ... } 重定向所有输出到日志文件
{
  torchrun --nnodes=1 --nproc_per_node=1 \
      occupancy_gen/12hz_processing/eval_12hz_with_occ3d.py \
      --ckpt "./ckpt/DiT/0600000.pt" \
      --vae_ckpt "./ckpt/VAE/epoch_296.pth" \
      --vae_config "./occupancy_gen/config/train_vae_4_DwT_L_me.py" \
      --num-workers 16 \
      --vis
} > $LOG_FILE 2>&1

# 获取任务退出码
EXIT_CODE=$?

# --- 3. 记录最终状态 ---
echo "---------------------------------------" >> $STATUS_FILE
if [ $EXIT_CODE -eq 0 ]; then
    echo "状态: 运行成功 (Success)" >> $STATUS_FILE
    echo "完成时间: $(date)" >> $STATUS_FILE
else
    echo "状态: 运行失败 (Failed)" >> $STATUS_FILE
    echo "错误代码: $EXIT_CODE" >> $STATUS_FILE
    echo "请检查日志最后部分: tail -n 20 $LOG_FILE" >> $STATUS_FILE
fi

# --- 4. 自动关机 ---
echo "任务结束，10秒后自动关机以停止计费..." >> $STATUS_FILE
sleep 10
shutdown