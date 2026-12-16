"""最小通信诊断：只做一次 all_reduce，确认这台机器上 NCCL / gloo 哪条路可用。

不加载模型、不碰数据，几秒内出结果，用来定位"卡间集合通信能不能用"。

用法（两个进程）：
  CUDA_VISIBLE_DEVICES=3 python train/diag_comm.py --rank 0 --world-size 2 &
  CUDA_VISIBLE_DEVICES=5 python train/diag_comm.py --rank 1 --world-size 2 &
  wait
环境变量可切换：BACKEND=nccl|gloo，以及 NCCL_P2P_DISABLE=1。
"""

from __future__ import annotations

import argparse
import os
import time

import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--world-size", type=int, default=2)
    ap.add_argument("--port", type=int, default=29601)
    ap.add_argument("--backend", default=os.environ.get("BACKEND", "nccl"))
    args = ap.parse_args()

    import torch.distributed as dist

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    dist.init_process_group(backend=args.backend,
                            init_method=f"tcp://127.0.0.1:{args.port}",
                            rank=args.rank, world_size=args.world_size)
    print(f"[rank{args.rank}] {args.backend} 进程组就绪 {time.time()-t0:.1f}s", flush=True)

    # 模拟训练里真正要同步的东西：4096 维向量 + 5 维向量
    a = torch.ones(4096, device=dev if args.backend == "nccl" else "cpu")
    b = torch.ones(5, device=dev if args.backend == "nccl" else "cpu")
    t1 = time.time()
    for _ in range(10):
        dist.all_reduce(a)
        dist.all_reduce(b)
    torch.cuda.synchronize() if args.backend == "nccl" else None
    print(f"[rank{args.rank}] all_reduce x20 用时 {time.time()-t1:.2f}s  "
          f"a[0]={a[0].item():.1f} b[0]={b[0].item():.1f}", flush=True)
    dist.barrier()
    dist.destroy_process_group()
    print(f"[rank{args.rank}] OK", flush=True)


if __name__ == "__main__":
    main()
