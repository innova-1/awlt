"""先验除法去偏（PriDe 口径）：估出选项 ID 的先验，从读出概率里除掉。

做法与 Zheng et al.（PriDe）一致：
  1. 在**校准集**上把选项轮转，对每道题取各轮预测概率的平均——内容被轮转
     平均掉，剩下的就是"某个槽位被选的倾向"，即先验 α_j。
  2. 在**评测集**上把读出概率除以先验再归一化：p'_i ∝ p_i / α_i。
  3. 校准集与评测集不重叠，避免自己给自己打分。

输入是 probe_bias.py --dump 落盘的逐题结果（含每轮的 probs 向量）。

用法：
  python eval/probes/analyze_debias.py --dump /tmp/bias/abcd_probs.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def slot_prior(items: list[dict], n_slots: int) -> list[float]:
    """每道题先在轮转上平均，再跨题平均；内容方向被抵消，只剩槽位倾向。"""
    acc = [0.0] * n_slots
    n = 0
    for it in items:
        k = it["k"]
        avg = [0.0] * k
        for probs in it["probs"]:
            for j in range(k):
                avg[j] += probs[j] / len(it["probs"])
        for j in range(k):
            acc[j] += avg[j]
        n += 1
    return [a / n for a in acc]


def decide(probs: list[float], prior: list[float] | None, k: int):
    if prior is None:
        return max(range(k), key=lambda j: probs[j])
    adj = [probs[j] / max(prior[j], 1e-6) for j in range(k)]
    return max(range(k), key=lambda j: adj[j])


def accuracy(items: list[dict], prior: list[float] | None) -> float:
    ok = 0
    for it in items:
        k = it["k"]
        p = it["probs"][0]          # rot=0，即不轮转的原始题面
        if decide(p, prior, k) == it["gold_i"]:
            ok += 1
    return ok / len(items)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--calib-frac", type=float, default=0.2,
                    help="用于估计先验的题目比例")
    args = ap.parse_args()

    items = json.loads(Path(args.dump).read_text(encoding="utf-8"))
    n = len(items)
    n_calib = max(1, int(n * args.calib_frac))
    calib, evalset = items[:n_calib], items[n_calib:]
    n_slots = max(it["k"] for it in items)

    prior_calib = slot_prior(calib, n_slots)
    prior_oracle = slot_prior(evalset, n_slots)

    print(f"校准集 {len(calib)} 题，评测集 {len(evalset)} 题\n")
    print("| 槽位 | 校准集估计的先验 | 评测集自身的先验 |")
    print("|---|---:|---:|")
    for j in range(min(n_slots, 4)):
        print(f"| 槽 {j+1} | {100*prior_calib[j]:.1f}% | {100*prior_oracle[j]:.1f}% |")

    raw = accuracy(evalset, None)
    deb = accuracy(evalset, prior_calib)
    orc = accuracy(evalset, prior_oracle)

    print(f"\n| 口径 | 准确率 |")
    print(f"|---|---:|")
    print(f"| 原始读出 | {100*raw:.2f}% |")
    print(f"| 先验除法（校准集估的先验） | {100*deb:.2f}% |")
    print(f"| 先验除法（用评测集自己的先验，上界参考） | {100*orc:.2f}% |")


if __name__ == "__main__":
    main()
