#!/usr/bin/env bash
# 数据并行启动器：每个 rank 一个独立进程、一张卡、一份日志。
#
# 不使用 torch.mp.spawn：CUDA 初始化之后再 fork 会挂死，现象是十分钟没有任何输出。
#
# 用法：
#   [SCRIPT=train/xxx.py] train/launch_dp.sh <master_port> <gpu列表> [脚本参数...]
# 例：
#   SCRIPT=train/anchor_distill.py train/launch_dp.sh 29560 3,4,5,6 --epochs 6
# 默认脚本是 train/anchor_train.py。
set -u

PORT=$1
GPUS=$2
shift 2
SCRIPT="${SCRIPT:-train/anchor_train.py}"

IFS=',' read -ra ARR <<< "$GPUS"
N=${#ARR[@]}
PIDS=()

for i in "${!ARR[@]}"; do
  echo "[launch] rank $i -> GPU ${ARR[$i]} (共 $N 个)  script=$SCRIPT"
  CUDA_VISIBLE_DEVICES="${ARR[$i]}" \
  HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO NCCL_IB_DISABLE=1 \
  PYTHONUNBUFFERED=1 \
    /ssd/yanjc/anaconda3/envs/awlt/bin/python -u "$SCRIPT" \
      --rank "$i" --world-size "$N" --master-port "$PORT" "$@" \
      > "/tmp/anchor_rank${i}.log" 2>&1 &
  PIDS+=($!)
done

FAIL=0
for p in "${PIDS[@]}"; do
  wait "$p" || FAIL=1
done
echo "[launch] 全部退出（fail=$FAIL），日志见 /tmp/anchor_rank*.log"
exit $FAIL
