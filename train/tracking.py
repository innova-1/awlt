"""wandb 封装，约定与 jev-latent-loop 保持一致（ADR-040）。

  · project = `awlt`；group = 阶段（如 s1-anchor）；name = run_id
  · 日志目录固定 `/ssd/yanjc/log/awlt/wandb`（/home 空间紧）
  · 在线初始化失败自动退回 offline，并打印 `wandb sync` 命令，不阻塞训练
  · `enabled=False`（如非 rank0）时所有调用都是空操作
"""

from __future__ import annotations

import os
import time
from pathlib import Path

PROJECT = "awlt"
WANDB_DIR = Path("/ssd/yanjc/log/awlt/wandb")


class Tracker:
    """wandb run 的薄封装；run=None 时全部空操作。"""

    def __init__(self, run=None, mode: str = "disabled"):
        self.run, self.mode = run, mode

    @property
    def url(self) -> str:
        return getattr(self.run, "url", "") or ""

    def log(self, data: dict, step: int | None = None):
        if self.run is not None:
            self.run.log(data, step=step)

    def summary(self, data: dict):
        if self.run is not None:
            for k, v in data.items():
                self.run.summary[k] = v

    def file(self, path, name: str | None = None, kind: str = "results"):
        if self.run is not None:
            import wandb
            art = wandb.Artifact(name or Path(path).stem, type=kind)
            art.add_file(str(path))
            self.run.log_artifact(art)

    def finish(self):
        if self.run is not None:
            self.run.finish()


def default_run_id(prefix: str = "anchor") -> str:
    return f"{prefix}-{time.strftime('%Y%m%d-%H%M%S')}"


def init_tracker(run_id: str, group: str, config: dict, tags=(), job_type: str = "train",
                 mode: str | None = None, enabled: bool = True) -> Tracker:
    if not enabled:
        return Tracker(None, "disabled")
    mode = mode or os.environ.get("WANDB_MODE") or "online"
    if mode == "disabled":
        return Tracker(None, "disabled")

    WANDB_DIR.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("WANDB_DIR", str(WANDB_DIR))

    import wandb

    def _init(m):
        return wandb.init(project=PROJECT, group=group, name=run_id, tags=list(tags),
                          config=config, job_type=job_type, dir=str(WANDB_DIR), mode=m,
                          settings=wandb.Settings(init_timeout=90))

    try:
        run = _init(mode)
        print(f"[wandb] {mode} {getattr(run, 'url', '')}", flush=True)
        return Tracker(run, mode)
    except Exception as e:
        print(f"[wandb] {mode} 初始化失败（{type(e).__name__}: {e}），退回 offline；"
              f"之后用 `wandb sync {WANDB_DIR}/wandb/offline-run-*` 补传", flush=True)
        try:
            return Tracker(_init("offline"), "offline")
        except Exception as e2:
            print(f"[wandb] offline 也失败（{type(e2).__name__}），本次不记录", flush=True)
            return Tracker(None, "disabled")
