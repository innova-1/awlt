"""为 5 折 CV 构造全部 812 道四选一题的 teacher（位置边缘化 + 温度标定）。

与 build_teacher.py 同一口径（题面 = anchor_distill.render，k=4 轮转，按内容平均），
只是不再只取 seed0 的训练部分，而是覆盖所有四选一有效题。
支持分片并行：每片把结果写到自己的 json，最后用 --merge 合并并拟合 τ。

用法：
  CUDA_VISIBLE_DEVICES=2 python train/build_teacher_cv.py --part 0 --parts 4 \
      --out /tmp/teacher_all_0.json
  ...
  python train/build_teacher_cv.py --merge /tmp/teacher_all_*.json \
      --out /ssd/yanjc/results/anchor/teacher_all.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "train"))

from mmar_data import load_mmar  # noqa: E402
from anchor_distill import gold_index, render  # noqa: E402
from build_teacher import content_avg, fit_tau  # noqa: E402

META = "/ssd/yanjc/Data/audio/mmar/meta/MMAR-meta.json"
AUDIO_ROOT = "/ssd/yanjc/Data/audio/mmar/extract"


def all_samples():
    samples = [s for s in load_mmar(META, AUDIO_ROOT) if len(s.choices) == 4]
    return [s for s in samples if gold_index(s) is not None]


def run_part(part: int, parts: int, out: str, model_path: str, device: str) -> None:
    from adapters import Salmonn2Adapter
    from readout import resolve_label_ids

    samples = all_samples()
    mine = samples[part::parts]
    print(f"[part {part}/{parts}] {len(mine)} 题", flush=True)
    adapter = Salmonn2Adapter(model_path, device=device, dtype="bfloat16")
    adapter.load()
    label_ids = resolve_label_ids(adapter.processor.tokenizer, 4)
    rows = []
    for i, s in enumerate(mine, 1):
        probs_by_rot = []
        for rot in range(4):
            order = [(j - rot) % 4 for j in range(4)]
            rotated = [s.choices[o] for o in order]
            probs = adapter.forward_logits(s.audio, render(s.question, rotated), label_ids)
            probs_by_rot.append(probs)
        p = content_avg({"k": 4, "probs": probs_by_rot})
        rows.append({"id": s.id, "p": p, "gold": gold_index(s)})
        if i % 25 == 0:
            print(f"  {i}/{len(mine)}", flush=True)
    Path(out).write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    print(f"[done] {len(rows)} -> {out}", flush=True)


def merge(paths: list[str], out: str) -> None:
    rows = []
    for p in paths:
        rows.extend(json.loads(Path(p).read_text(encoding="utf-8")))
    # 去重（同一 id 只留一份）
    seen, uniq = set(), []
    for r in rows:
        if r["id"] in seen:
            continue
        seen.add(r["id"])
        uniq.append(r)
    probs = np.array([r["p"] for r in uniq], dtype=np.float64)
    gold = np.array([r["gold"] for r in uniq])
    tau, nll = fit_tau(probs, gold)
    acc = float((probs.argmax(1) == gold).mean())
    print(f"[merge] {len(uniq)} 题  acc {100*acc:.2f}%  τ={tau:.2f}  NLL {nll:.4f}")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps({"tau": tau, "rows": uniq}, ensure_ascii=False),
                         encoding="utf-8")
    print(f"[done] -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", type=int, default=None)
    ap.add_argument("--parts", type=int, default=4)
    ap.add_argument("--merge", nargs="+", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model-path", default="/ssd/yanjc/models/SALMONN-2-8B")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if args.merge:
        merge(args.merge, args.out)
    else:
        run_part(args.part or 0, args.parts, args.out, args.model_path, args.device)


if __name__ == "__main__":
    main()
