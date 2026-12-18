"""分析 oracle headroom（R1 错但后续某 R 能救的那部分题）在 logits / 概率上的特点。

输入：812 条 5 折 OOF 的 per_r.json（每题目 4 个选项概率）。
分组：
  R1 对
  fixable : R1 错，且 R2..R4 至少一个对（oracle 能救）
  unfixable: R1 错，R2..R4 全错
分析维度：
  · 分组的 R1 概率特征（maxprob / 熵 / margin / gold 概率 / gold 排名 / top1-top2 logit gap）
  · fixable 题由哪个 R 救、在救的那一步的概率/置信特征
  · 位置（gold 下标、R1 预测下标）分布
  · 多步概率变化（L1 距离）、ens4 能否抓住
  · 按 gold 排名（R1 里 gold 是第几）看后续各 R 的准确率
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np


def entropy(p):
    return -sum(x * math.log(max(x, 1e-12)) for x in p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default="/ssd/yanjc/results/anchor/loop_cv5_oof_e12.per_r.json")
    args = ap.parse_args()
    d = json.loads(Path(args.preds).read_text(encoding="utf-8"))
    Rs = sorted(int(k) for k in d["R"])
    rows = {r: d["R"][str(r)] for r in Rs}
    n = len(rows[Rs[0]])
    gold = np.array([x["gold"] for x in rows[Rs[0]]])
    P = {r: np.array([x["probs"] for x in rows[r]]) for r in Rs}
    pred = {r: P[r].argmax(1) for r in Rs}
    corr = {r: pred[r] == gold for r in Rs}
    r1 = corr[Rs[0]]
    any_corr = np.zeros(n, dtype=bool)
    for r in Rs:
        any_corr |= corr[r]
    fixable = (~r1) & any_corr
    unfixable = (~r1) & (~any_corr)
    print(f"n={n}  R1 acc {100*r1.mean():.2f}%  oracle {100*any_corr.mean():.2f}%  "
          f"fixable {fixable.sum()} ({100*fixable.mean():.1f}%)  "
          f"unfixable {unfixable.sum()} ({100*unfixable.mean():.1f}%)")

    def feats(probs, gold_idx):
        p = np.asarray(probs, float)
        s = np.sort(p)[::-1]
        lp = np.log(np.clip(p, 1e-12, None))
        g = p[gold_idx]
        rank = int((p > g).sum()) + 1
        return {
            "maxprob": s[0], "entropy": entropy(p), "margin": s[0] - s[1],
            "logit_gap": float(lp.max() - np.sort(lp)[-2]),
            "gold_prob": g, "gold_rank": rank,
            "gold_gap_to_top": s[0] - g,
            "gold_logit_gap_to_top": float(lp.max() - lp[gold_idx]),
        }

    all_f = {r: [feats(P[r][i], gold[i]) for i in range(n)] for r in Rs}

    def summarize(name, idx):
        idx = np.where(idx)[0]
        if len(idx) == 0:
            print(f"\n== {name}: 空")
            return
        print(f"\n== {name} (n={len(idx)}) ==")
        keys = ["maxprob", "entropy", "margin", "logit_gap", "gold_prob",
                "gold_rank", "gold_gap_to_top", "gold_logit_gap_to_top"]
        for k in keys:
            v = np.array([all_f[Rs[0]][i][k] for i in idx])
            print(f"  {k:22s} mean {v.mean():.3f}  median {np.median(v):.3f}  "
                  f"q25 {np.percentile(v,25):.3f}  q75 {np.percentile(v,75):.3f}")
        ranks = Counter(all_f[Rs[0]][i]["gold_rank"] for i in idx)
        print(f"  gold_rank 分布: {dict(sorted(ranks.items()))}")
        print(f"  gold 下标分布: {dict(sorted(Counter(int(gold[i]) for i in idx).items()))}")
        print(f"  R1 预测下标分布: {dict(sorted(Counter(int(pred[Rs[0]][i]) for i in idx).items()))}")

    summarize("R1 对", r1)
    summarize("fixable（R1 错、后续能救）", fixable)
    summarize("unfixable（R1 错、后续也错）", unfixable)

    # fixable 由哪个 R 救
    print("\n== fixable 的救回 R ==")
    c = Counter()
    for i in np.where(fixable)[0]:
        for r in Rs[1:]:
            if corr[r][i]:
                c[r] += 1
                break
    print("  首个救回 R:", dict(sorted(c.items())))
    print("  任一后续 R 对的次数:", {r: int((fixable & corr[r]).sum()) for r in Rs[1:]})

    # 在救回的那个 R 上，特征如何？与 R1 的变化
    print("\n== fixable 在救回 R 上的特征（取首个救回 R）==")
    deltas = []
    l1s = []
    conf_hi, ent_hi = [], []
    for i in np.where(fixable)[0]:
        rr = next(r for r in Rs[1:] if corr[r][i])
        f1, fh = all_f[1][i], all_f[rr][i]
        deltas.append(fh["gold_prob"] - f1["gold_prob"])
        l1s.append(float(np.abs(P[rr][i] - P[1][i]).sum()))
        conf_hi.append(fh["maxprob"]); ent_hi.append(fh["entropy"])
    print(f"  gold_prob 变化 Δ mean {np.mean(deltas):+.3f} median {np.median(deltas):+.3f}")
    print(f"  L1(probs_R - probs_R1) mean {np.mean(l1s):.3f} median {np.median(l1s):.3f}")
    print(f"  救回 R 的 maxprob mean {np.mean(conf_hi):.3f} median {np.median(conf_hi):.3f}")
    print(f"  救回 R 的 entropy mean {np.mean(ent_hi):.3f} median {np.median(ent_hi):.3f}")

    # R1 里 gold 排名 vs 后续各 R 的准确率（条件分析）
    print("\n== 按 R1 的 gold 排名分组，后续各 R 的准确率（只对 R1 错的题）==")
    for rank in [1, 2, 3, 4]:
        idx = np.where([(not r1[i]) and all_f[1][i]["gold_rank"] == rank for i in range(n)])[0]
        if len(idx) == 0:
            continue
        accs = {r: float(corr[r][idx].mean()) for r in Rs}
        print(f"  gold_rank={rank} n={len(idx):3d}: " +
              "  ".join(f"R{r} {100*accs[r]:.1f}" for r in Rs) +
              f"  (oracle {100*any_corr[idx].mean():.1f})")

    # 按 R1 top1-top2 logit gap 分组，看 fixable 比例
    print("\n== 按 R1 的 top1-top2 logit gap 分箱（只对 R1 错）==")
    gaps = np.array([all_f[1][i]["logit_gap"] for i in range(n)])
    wrong_idx = np.where(~r1)[0]
    order = wrong_idx[np.argsort(gaps[wrong_idx])]
    for b, chunk in enumerate(np.array_split(order, 4)):
        print(f"  gap bin{b} [{gaps[chunk].min():.2f},{gaps[chunk].max():.2f}] n={len(chunk)} "
              f"fixable {100*fixable[chunk].mean():.1f}%  "
              f"oracle {100*any_corr[chunk].mean():.1f}%")

    # ens4 与 fixable 的关系
    ens4 = np.mean([P[r] for r in Rs], axis=0).argmax(1)
    print(f"\n== ens4（4 R 概率平均）: acc {100*(ens4==gold).mean():.2f}% ==")
    print(f"  ens4 对但 R1 错: {int(((ens4==gold)&(~r1)).sum())}  "
          f"(其中 fixable {int(((ens4==gold)&fixable).sum())}, unfixable {int(((ens4==gold)&unfixable).sum())})")
    print(f"  fixable 中 ens4 能对: {100*(ens4[fixable]==gold[fixable]).mean():.1f}%  "
          f"unfixable 中 ens4 能对: {100*(ens4[unfixable]==gold[unfixable]).mean():.1f}%")

    # R1 错误的高置信度 vs 低置信度：fixable 占比
    print("\n== R1 错题的置信度与 fixable ==")
    for name, sel in [("maxprob<0.7", P[1].max(1) < 0.7),
                      ("0.7<=maxprob<0.9", (P[1].max(1) >= 0.7) & (P[1].max(1) < 0.9)),
                      ("maxprob>=0.9", P[1].max(1) >= 0.9)]:
        idx = np.where(sel & (~r1))[0]
        if len(idx):
            print(f"  {name:18s} n={len(idx):3d}  fixable {100*fixable[idx].mean():.1f}%  "
                  f"oracle {100*any_corr[idx].mean():.1f}%")


if __name__ == "__main__":
    main()
