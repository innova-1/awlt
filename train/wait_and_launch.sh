#!/usr/bin/env bash
# 等一张有空闲显存的卡，再启动训练。
#
# 背景：这台机器被多人共用，8B 权重需要约 20 GB，直接启动经常撞上别人的进程而 OOM。
# 与其反复试，不如轮询 nvidia-smi，等某张卡释放出足够显存再起。
#
# 用法：
#   train/wait_and_launch.sh <最少空闲MiB> <日志路径> [训练脚本及参数...]
# 例：
#   train/wait_and_launch.sh 21000 /tmp/distill.log \
#     train/anchor_distill.py --epochs 6 --lora-r 4 --wandb-mode offline
set -u

NEED=${1:-21000}
LOG=${2:-/tmp/distill.log}
shift 2
SCRIPT=$1
shift

echo "[wait] 需要 >= ${NEED} MiB 空闲显存，每 ${POLL_INTERVAL:-10}s 检查一次；日志 $LOG"

while true; do
  GPU=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits |
        awk -v need="$NEED" -F', ' '$2 >= need {print $1; exit}')
  if [ -n "${GPU:-}" ]; then
    echo "[wait] $(date '+%H:%M:%S') 选中 GPU $GPU，开始训练"
    CUDA_VISIBLE_DEVICES="$GPU" \
    HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    PYTHONUNBUFFERED=1 \
      /ssd/yanjc/anaconda3/envs/awlt/bin/python -u "$SCRIPT" "$@" > "$LOG" 2>&1
    echo "[wait] 训练结束，退出码 $?；日志 $LOG"
    exit 0
  fi
  sleep "${POLL_INTERVAL:-10}"
done
