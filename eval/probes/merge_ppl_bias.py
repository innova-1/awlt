"""把分片跑出来的 probe_bias dump 合并，并给出"位置边缘化"的去偏效果。

分片是为了把 1000 题摊到多张卡上；每片是同一批样本的一个连续区间，
合并后按 id 去重（否则重叠的题会被重复计分）。

三种决策口径都在**内容**上取 argmax，因此可以直接比较：
  raw  ：只看 rot=0 那一次读出（现状做法）
  marg ：把各轮概率按内容累加平均后再决策（位置边缘化）
  vote ：每轮 argmax 换算成内容后多数投票

用法：
  python eval/probes/merge_ppl_bias.py /tmp/bias/full_0.json \
    /tmp/bias/full_1.json /tmp/bias/full_2.json
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from math import erfc, sqrt
from pathlib import Path


def content_probs(it) -> list[float]:
    """把每一轮的位置概率换算到内容轴上，再按轮平均。"""
    k = it["k"]
    tot = [0.0] * k
    for r, p in enumerate(it["probs"]):
        for c in range(k):
            tot[c] += p[(c + r) % k] / k
    return tot


def vote_content(it) -> list[int]:
    k = it["k"]
    votes = Counter()
    for r, p in enumerate(it["probs"]):
        j = max(range(k), key=lambda t: p[t])
        votes[(j - r) % k] += 1
    return votes


def raw_content_probs(it) -> list[float]:
    """rot=0 那一次读出，位置即内容（因为没轮转）。"""
    return list(it["probs"][0])


def evaluate(items, decide) -> dict:
    """decide(it, cp) -> (预测内容下标, 用于算置信/Brier 的内容概率向量)。"""
    n = len(items)
    conf, corr, brier, ok = [], [], [], {}
    for it in items:
        k = it["k"]
        j, vec = decide(it, content_probs(it))
        conf.append(vec[j])
        corr.append(int(j == it["gold_i"]))
        ok[it["id"]] = int(j == it["gold_i"])
        brier.append(sum((vec[t] - (1.0 if t == it["gold_i"] else 0.0)) ** 2 for t in range(k)))
    bins = [[] for _ in range(10)]
    for c, y in zip(conf, corr):
        bins[min(9, int(c * 10))].append((c, y))
    ece = sum(len(b) / n * abs(sum(c for c, _ in b) / len(b) - sum(y for _, y in b) / len(b))
              for b in bins if b)
    return {"acc": sum(corr) / n, "conf": sum(conf) / n, "ece": ece,
            "brier": sum(brier) / n, "ok": ok}


def main() -> None:
    items: dict[str, dict] = {}
    for path in sys.argv[1:]:
        for it in json.loads(Path(path).read_text(encoding="utf-8")):
            items[it["id"]] = it
    items = list(items.values())
    n = len(items)
    print(f"合并 {n} 题（来自 {len(sys.argv) - 1} 片）\n")

    def _raw(it, cp):
        v = raw_content_probs(it)
        return max(range(it["k"]), key=lambda t: v[t]), v

    def _marg(it, cp):
        return max(range(it["k"]), key=lambda t: cp[t]), cp

    def _vote(it, cp):
        return vote_content(it).most_common(1)[0][0], cp

    methods = {"单次读出(rot=0)": _raw, "位置边缘化": _marg, "多数投票": _vote}
    results = {}
    print("| 口径 | 准确率 | 平均置信 | ECE | Brier |")
    print("|---|---:|---:|---:|---:|")
    for name, fn in methods.items():
        r = evaluate(items, fn)
        results[name] = r
        print(f"| {name} | {100*r['acc']:.2f}% | {100*r['conf']:.1f}% | "
              f"{100*r['ece']:.2f}% | {r['brier']:.4f} |")

    def mcnemar(a, b):
        n01 = sum(1 for i in a if a[i] and not b[i])
        n10 = sum(1 for i in a if not a[i] and b[i])
        if n01 + n10 == 0:
            return n01, n10, 1.0
        z = (abs(n01 - n10) - 1) / sqrt(n01 + n10)
        return n01, n10, erfc(z / sqrt(2))

    base = results["单次读出(rot=0)"]["ok"]
    print()
    for name in ("位置边缘化", "多数投票"):
        n01, n10, p = mcnemar(base, results[name]["ok"])
        print(f"单次 vs {name}: 仅单次对 {n01}, 仅{name}对 {n10}, p={p:.3f}")


if __name__ == "__main__":
    main()
