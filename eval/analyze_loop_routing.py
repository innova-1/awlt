"""分析 loop 评测的逐 R 逐题预测：oracle headroom 与置信度路由信号。

输入是 eval/eval_loop.py 产出的 per_r.json。
输出（打印 + 可选 json）：
  1. 每个 R 的准确率 / 平均置信 / ECE；
  2. oracle over R：每题选一个最好的 R 能到多少（headroom）；
     以及 R=1 正确但后步变错 / R=1 错但后步变对 的题数；
  3. R=1 的置信信号（max-prob / margin / 熵）对"答对"的 AUROC、risk-coverage；
  4. 简单路由策略的 accuracy-vs-steps 曲线：
       · 按 R=1 置信度阈值：低置信度用更大 R；
       · 按 R=1 与 R=2 是否分歧：分歧用更大 R。
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def auroc(scores, labels):
    """scores: 越大越可信；labels: bool（答对）。秩和法，处理并列取平均秩。"""
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    pos_rank_sum = sum(ranks[i] for i in range(len(scores)) if labels[i])
    return (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def ece(confs, labels, bins=10):
    n = len(confs)
    tot = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i in range(n) if (lo <= confs[i] < hi) or (b == bins - 1 and confs[i] == 1.0)]
        if not idx:
            continue
        c = sum(confs[i] for i in idx) / len(idx)
        a = sum(1 for i in idx if labels[i]) / len(idx)
        tot += len(idx) / n * abs(c - a)
    return tot


def entropy(p):
    return -sum(x * math.log(max(x, 1e-12)) for x in p)


def risk_coverage(confs, labels, points=(0.1, 0.2, 0.5, 0.8, 1.0)):
    order = sorted(range(len(confs)), key=lambda i: -confs[i])
    out = {}
    for cov in points:
        k = max(1, int(round(cov * len(order))))
        sel = order[:k]
        out[f"{cov:.1f}"] = {"coverage": k / len(order),
                             "acc": sum(1 for i in sel if labels[i]) / k}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    d = json.loads(Path(args.preds).read_text(encoding="utf-8"))
    Rs = sorted(int(k) for k in d["R"])
    by_r = {r: d["R"][str(r)] for r in Rs}
    n = len(by_r[Rs[0]])
    ids = [row["id"] for row in by_r[Rs[0]]]
    gold = [row["gold"] for row in by_r[Rs[0]]]
    res = {"ckpt": d["ckpt"], "n": n, "per_R": {}, "routing": {}}

    print(f"== {d['ckpt']}  n={n} ==")
    for r in Rs:
        rows = by_r[r]
        acc = sum(row["pred"] == row["gold"] for row in rows) / n
        confs = [row["conf"] for row in rows]
        labels = [row["pred"] == row["gold"] for row in rows]
        e = ece(confs, labels)
        res["per_R"][r] = {"acc": acc, "conf": sum(confs) / n, "ece": e}
        print(f"  R={r}: acc {100*acc:.2f}%  conf {100*sum(confs)/n:.1f}%  ECE {100*e:.2f}%")

    # oracle over R
    oracle_ok = 0
    fixed = broken = 0
    for i in range(n):
        preds = [by_r[r][i]["pred"] for r in Rs]
        oks = [p == gold[i] for p in preds]
        oracle_ok += int(any(oks))
        if not oks[0] and any(oks[1:]):
            fixed += 1
        if oks[0] and not all(oks[1:]):
            broken += 1
    best_fixed = max(res["per_R"][r]["acc"] for r in Rs)
    res["oracle"] = {"acc": oracle_ok / n, "best_fixed_R": best_fixed,
                     "headroom_pp": 100 * (oracle_ok / n - best_fixed),
                     "fixed_by_later_R": fixed, "broken_by_later_R": broken}
    print(f"\n  oracle(任一 R 对): {100*oracle_ok/n:.2f}%  最好固定 R: {100*best_fixed:.2f}%  "
          f"headroom {100*(oracle_ok/n-best_fixed):+.2f}pp")
    print(f"  R=1 错→后续对: {fixed} 题； R=1 对→后续有错: {broken} 题")

    # 置信度信号（以 R=1 为主）
    for r in Rs:
        rows = by_r[r]
        labels = [row["pred"] == row["gold"] for row in rows]
        maxp = [max(row["probs"]) for row in rows]
        margin = [sorted(row["probs"])[-1] - sorted(row["probs"])[-2] for row in rows]
        negent = [-entropy(row["probs"]) for row in rows]
        sig = {"maxprob": maxp, "margin": margin, "neg_entropy": negent}
        stats = {k: auroc(v, labels) for k, v in sig.items()}
        rc = risk_coverage(maxp, labels)
        res["per_R"][r]["auroc"] = stats
        res["per_R"][r]["risk_coverage_maxprob"] = rc
        print(f"  R={r} AUROC: " + "  ".join(f"{k} {v:.3f}" for k, v in stats.items()) +
              f" | risk-cov@50% acc {100*rc['0.5']['acc']:.1f}%")

    # 路由：按 R=1 置信度阈值，低置信度用 R_max
    r_hi = Rs[-1]
    conf1 = [row["conf"] for row in by_r[1]]
    pred1 = [row["pred"] for row in by_r[1]]
    pred_hi = [row["pred"] for row in by_r[r_hi]]
    curve = []
    for t in [i / 20 for i in range(21)]:
        use_hi = [c < t for c in conf1]
        preds = [pred_hi[i] if use_hi[i] else pred1[i] for i in range(n)]
        acc = sum(preds[i] == gold[i] for i in range(n)) / n
        steps = 1 + (r_hi - 1) * sum(use_hi) / n
        curve.append({"threshold": t, "acc": acc, "avg_steps": steps,
                      "frac_high": sum(use_hi) / n})
    res["routing"]["conf_threshold_R1_to_Rmax"] = curve
    best = max(curve, key=lambda x: x["acc"])
    print(f"\n  路由(conf<R1阈值→R={r_hi}): 最优 t={best['threshold']:.2f} "
          f"acc {100*best['acc']:.2f}%  平均步数 {best['avg_steps']:.2f}  "
          f"(R=1 {100*res['per_R'][1]['acc']:.2f}% / R={r_hi} {100*res['per_R'][r_hi]['acc']:.2f}%)")

    # 路由：R=1 与 R=2 分歧 → R_max
    if 2 in by_r:
        dis = [by_r[1][i]["pred"] != by_r[2][i]["pred"] for i in range(n)]
        preds = [pred_hi[i] if dis[i] else pred1[i] for i in range(n)]
        acc = sum(preds[i] == gold[i] for i in range(n)) / n
        steps = 1 + (r_hi - 1) * sum(dis) / n
        res["routing"]["disagree_R1_R2_to_Rmax"] = {
            "acc": acc, "avg_steps": steps, "frac_disagree": sum(dis) / n}
        print(f"  路由(R=1 vs R=2 分歧→R={r_hi}): acc {100*acc:.2f}%  "
              f"平均步数 {steps:.2f}  分歧比例 {100*sum(dis)/n:.1f}%")

    if args.out:
        Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[done] -> {args.out}")


if __name__ == "__main__":
    main()
