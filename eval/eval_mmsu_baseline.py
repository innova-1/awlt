"""MMSU 上的基线读出：单次读出 + 位置边缘化。

用途：给学生（一次前向 + 锚点 + LoRA）一个同数据集、同题面的对照。
  · 单次读出：与蒸馏学生在结构上最可比（都是 1 次前向）
  · 位置边缘化：4 次前向按内容平均，是蒸馏的 teacher 口径

题面与 train/anchor_distill.py、eval/eval_anchor.py 完全一致，只有读法不同。

用法：
  python eval/eval_mmsu_baseline.py --limit 1633 --dump /tmp/mmsu_base.preds.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))

from adapters import Salmonn2Adapter  # noqa: E402
from readout import LETTERS, resolve_label_ids  # noqa: E402

MMSU_ROOT = "/ssd/yanjc/Data/audio/mmsu"


def gold_index(choices, answer) -> int | None:
    if answer is None or any(c is None for c in choices):
        return None
    a = answer.strip()
    for i, c in enumerate(choices):
        if c.strip() == a:
            return i
    return None


def load_mmsu(limit: int | None = None) -> list[dict]:
    rows = []
    for line in (Path(MMSU_ROOT) / "manifest.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        g = gold_index(r["choices"], r["answer"])
        if g is None or not Path(r["audio"]).exists():
            continue
        rows.append({"id": r["id"], "audio": r["audio"], "question": r["question"],
                     "choices": r["choices"], "gold": g})
        if limit and len(rows) >= limit:
            break
    return rows


def render(question: str, choices: list[str]) -> str:
    opts = [f"({LETTERS[i]}) {c}" for i, c in enumerate(choices)]
    return (f"{question}\n" + "\n".join(opts) +
            "\n\nAnswer with the option's letter and its full text.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default="/ssd/yanjc/models/SALMONN-2-8B")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dump", default=None)
    ap.add_argument("--rotations", type=int, default=0,
                    help="0=全部轮转（算边缘化）；1=只读 rot=0（只取单次读出的完整概率，快 4 倍）")
    args = ap.parse_args()

    rows = load_mmsu(args.limit)
    print(f"[data] MMSU {len(rows)} 条", flush=True)

    adapter = Salmonn2Adapter(args.model_path, device=args.device, dtype="bfloat16")
    adapter.load()
    label_ids = resolve_label_ids(adapter.processor.tokenizer, 4)

    out = []
    secs_single, secs_multi = [], []
    ok_single = ok_marg = 0

    for i, r in enumerate(rows, 1):
        k = len(r["choices"])
        t0 = time.time()
        single_pred = None
        single_conf = None
        per_rot = []          # 每轮：(选中的内容下标)
        probs_by_rot = []
        for rot in range(1 if args.rotations == 1 else k):
            order = [(j - rot) % k for j in range(k)]
            rotated = [r["choices"][o] for o in order]
            inputs = adapter.build_inputs(r["audio"], render(r["question"], rotated))
            inputs = {kk: v.to(args.device) for kk, v in inputs.items() if hasattr(v, "to")}
            with torch.inference_mode():
                res = adapter.model(input_ids=inputs["input_ids"],
                                    attention_mask=inputs["attention_mask"],
                                    audio_features=inputs["audio_features"],
                                    audio_lengths=inputs["audio_lengths"],
                                    audio_counts=inputs["audio_counts"])
            p = torch.softmax(res.logits[0, -1, :][label_ids[:k]].float(), dim=-1).tolist()
            probs_by_rot.append(p)
            pick = max(range(k), key=lambda t: p[t])
            per_rot.append(order[pick])
            if rot == 0:
                single_pred = order[pick]
                single_conf = max(p)
                secs_single.append(time.time() - t0)
        secs_multi.append(time.time() - t0)

        # 边缘化：按内容累加平均
        tot = [0.0] * k
        for rot, p in enumerate(probs_by_rot):
            for c in range(k):
                tot[c] += p[(c + rot) % k] / k
        marg_pred = max(range(k), key=lambda t: tot[t])
        marg_conf = max(tot)

        ok_single += single_pred == r["gold"]
        ok_marg += marg_pred == r["gold"]
        out.append({"id": r["id"], "single": single_pred, "single_conf": single_conf,
                    "single_probs": probs_by_rot[0] if probs_by_rot else None,
                    "marg": marg_pred, "marg_conf": marg_conf,
                    "marg_probs": tot, "gold": r["gold"]})

        if i % 100 == 0:
            el = time.time() - t0
            print(f"  {i}/{len(rows)} ...", flush=True)

    n = len(rows)
    s1 = sorted(secs_single)
    sm = sorted(secs_multi)
    print(f"\n=== MMSU 基线  n={n}")
    import numpy as np
    def ece(conf, corr):
        conf = np.array(conf); corr = np.array(corr, dtype=float)
        bins = np.minimum((conf*10).astype(int), 9); e = 0.0
        for b in range(10):
            m = bins == b
            if m.any():
                e += m.mean() * abs(conf[m].mean() - corr[m].mean())
        return 100 * e
    cs = [o["single_conf"] for o in out]; cms = [o["marg_conf"] for o in out]
    ys = [o["single"] == o["gold"] for o in out]; ym = [o["marg"] == o["gold"] for o in out]
    print(f"  单次读出   {100*ok_single/n:.2f}%   置信 {100*statistics.fmean(cs):.1f}%   "
          f"ECE {ece(cs, ys):.2f}%   中位 {1000*statistics.median(s1):.0f} ms")
    print(f"  位置边缘化 {100*ok_marg/n:.2f}%   置信 {100*statistics.fmean(cms):.1f}%   "
          f"ECE {ece(cms, ym):.2f}%   中位 {1000*statistics.median(sm):.0f} ms（{k} 次前向）")

    if args.dump:
        Path(args.dump).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
        print(f"[dump] -> {args.dump}")


if __name__ == "__main__":
    main()
