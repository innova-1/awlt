"""稳定性检查：置信度路由的增益是不是阈值过拟合 / 小样本噪声。

做法：
  1. 按 video_id 分组把 163 条留出题反复随机切成 调阈值半 / 评估半（n_splits 次）；
     在调阈值半上选使路由准确率最高的阈值，在评估半上评估；
     报告 holdout 增益（相对 R=1 / R=2 / R=4）的均值、标准差、胜率。
  2. 嵌套 CV（2 折，按 video_id 分组）：每折用另一折选阈值，汇总 OOF 预测。
  3. 配对 bootstrap：对固定阈值 t 与嵌套阈值分别做 2000 次重采样，
     给准确率差（路由 - R=1，路由 - R=4）的 95% CI。
  4. 比较不同置信信号（maxprob / margin / neg_entropy）与不同目标 R（2/3/4）。
  5. 逐步路由（低置信度先 R=2，仍低再 R=4）也顺带评估。
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np


def video_id(sid: str) -> str:
    parts = sid.rsplit("_", 2)
    return parts[0] if len(parts) == 3 else sid


def entropy(p):
    return -sum(x * math.log(max(x, 1e-12)) for x in p)


def load_preds(path):
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    Rs = sorted(int(k) for k in d["R"])
    by_r = {r: d["R"][str(r)] for r in Rs}
    n = len(by_r[Rs[0]])
    ids = [row["id"] for row in by_r[Rs[0]]]
    gold = [row["gold"] for row in by_r[Rs[0]]]
    preds = {r: [row["pred"] for row in by_r[r]] for r in Rs}
    probs = {r: [row["probs"] for row in by_r[r]] for r in Rs}
    confs = {r: [row["conf"] for row in by_r[r]] for r in Rs}
    return Rs, n, ids, gold, preds, probs, confs


def signal_values(probs_r, name):
    if name == "maxprob":
        return [max(p) for p in probs_r]
    if name == "margin":
        return [sorted(p)[-1] - sorted(p)[-2] for p in probs_r]
    if name == "neg_entropy":
        return [-entropy(p) for p in probs_r]
    raise ValueError(name)


def routed_preds(sig, pred1, pred_hi, thresh):
    return [pred_hi[i] if sig[i] < thresh else pred1[i] for i in range(len(sig))]


def acc_of(preds, gold, idx=None):
    if idx is None:
        idx = range(len(gold))
    return sum(preds[i] == gold[i] for i in idx) / len(idx)


def tune_threshold(sig, pred1, pred_hi, gold, idx):
    """在 idx 上选使准确率最高的阈值（并列取使平均步数最小的，即更大的阈值）。"""
    lo, hi = min(sig), max(sig)
    span = hi - lo if hi > lo else 1.0
    best_t, best_key = hi + 1e-9, None
    for k in range(0, 101):
        t = lo + span * k / 100.0
        p = routed_preds(sig, pred1, pred_hi, t)
        acc = acc_of(p, gold, idx)
        steps = 1 + sum(1 for i in idx if sig[i] < t) / len(idx) * (0)  # placeholder
        key = (acc, t)  # 并列时阈值更大（更多留 R=1）
        if best_key is None or key > best_key:
            best_key, best_t = key, t
    return best_t


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True)
    ap.add_argument("--splits", type=int, default=200)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    Rs, n, ids, gold, preds, probs, confs = load_preds(args.preds)
    print(f"== {args.preds}  n={n}  Rs={Rs} ==")
    rng = random.Random(args.seed)
    groups = sorted({video_id(x) for x in ids})
    print(f"  video_id 组数 {len(groups)}")

    results = {}

    # 1) 随机半切（按组），调阈值 -> 评估
    for sig_name in ["maxprob", "margin", "neg_entropy"]:
        sigs = {r: signal_values(probs[r], sig_name) for r in Rs}
        for r_hi in Rs[1:]:
            gains_vs_r1, gains_vs_r2, gains_vs_rhi, steps_list = [], [], [], []
            for _ in range(args.splits):
                gs = groups[:]
                rng.shuffle(gs)
                half = len(gs) // 2
                tune_g = set(gs[:half])
                tune_idx = [i for i in range(n) if video_id(ids[i]) in tune_g]
                eval_idx = [i for i in range(n) if video_id(ids[i]) not in tune_g]
                if not tune_idx or not eval_idx:
                    continue
                t = tune_threshold(sigs[1], preds[1], preds[r_hi], gold, tune_idx)
                p = routed_preds(sigs[1], preds[1], preds[r_hi], t)
                a = acc_of(p, gold, eval_idx)
                gains_vs_r1.append(a - acc_of(preds[1], gold, eval_idx))
                gains_vs_r2.append(a - acc_of(preds[2], gold, eval_idx) if 2 in preds else 0.0)
                gains_vs_rhi.append(a - acc_of(preds[r_hi], gold, eval_idx))
                steps_list.append(1 + (r_hi - 1) * sum(1 for i in eval_idx if sigs[1][i] < t) / len(eval_idx))
            g1 = np.array(gains_vs_r1)
            g2 = np.array(gains_vs_r2)
            ghi = np.array(gains_vs_rhi)
            key = f"{sig_name}->R{r_hi}"
            results[key] = {
                "gain_vs_R1_mean": float(g1.mean()), "gain_vs_R1_sd": float(g1.std()),
                "gain_vs_R1_win": float((g1 > 0).mean()),
                "gain_vs_R2_mean": float(g2.mean()), "gain_vs_R2_win": float((g2 > 0).mean()),
                "gain_vs_Rhi_mean": float(ghi.mean()), "gain_vs_Rhi_win": float((ghi > 0).mean()),
                "avg_steps": float(np.mean(steps_list)),
            }
            print(f"  [{key}] holdout gain vs R1 {100*g1.mean():+.2f}±{100*g1.std():.2f}pp "
                  f"(win {100*(g1>0).mean():.0f}%) | vs R2 {100*g2.mean():+.2f}pp "
                  f"(win {100*(g2>0).mean():.0f}%) | vs R{r_hi} {100*ghi.mean():+.2f}pp "
                  f"(win {100*(ghi>0).mean():.0f}%) | steps {np.mean(steps_list):.2f}")

    # 2) 嵌套 2 折（按组，固定分组一次）
    print("\n== 嵌套 2 折（maxprob -> R4）==")
    sig = signal_values(probs[1], "maxprob")
    r_hi = Rs[-1]
    gs = groups[:]
    rng.shuffle(gs)
    folds = [set(gs[: len(gs) // 2]), set(gs[len(gs) // 2:])]
    oof = [None] * n
    thresholds = []
    for f in range(2):
        tune_idx = [i for i in range(n) if video_id(ids[i]) in folds[f]]
        eval_idx = [i for i in range(n) if video_id(ids[i]) not in folds[f]]
        t = tune_threshold(sig, preds[1], preds[r_hi], gold, tune_idx)
        thresholds.append(t)
        p = routed_preds(sig, preds[1], preds[r_hi], t)
        for i in eval_idx:
            oof[i] = p[i]
    acc_oof = acc_of(oof, gold)
    print(f"  thresholds={thresholds}  OOF acc {100*acc_oof:.2f}%  "
          f"(R1 {100*acc_of(preds[1], gold):.2f}%  R{r_hi} {100*acc_of(preds[r_hi], gold):.2f}%)")
    results["nested_2fold"] = {"thresholds": thresholds, "oof_acc": acc_oof}

    # 3) 配对 bootstrap（固定阈值 0.65 与 OOF 阈值）
    print("\n== 配对 bootstrap ==")
    for name, routed in [("fixed_t0.65", routed_preds(sig, preds[1], preds[r_hi], 0.65)),
                         ("nested_oof", oof)]:
        diffs_r1, diffs_rhi = [], []
        for _ in range(args.boot):
            idx = [rng.randrange(n) for _ in range(n)]
            a = acc_of(routed, gold, idx)
            diffs_r1.append(a - acc_of(preds[1], gold, idx))
            diffs_rhi.append(a - acc_of(preds[r_hi], gold, idx))
        d1 = np.array(diffs_r1); dh = np.array(diffs_rhi)
        ci1 = np.percentile(d1, [2.5, 97.5]); cih = np.percentile(dh, [2.5, 97.5])
        results[f"boot_{name}"] = {
            "acc": acc_of(routed, gold),
            "vs_R1_mean": float(d1.mean()), "vs_R1_ci95": [float(ci1[0]), float(ci1[1])],
            "vs_Rhi_mean": float(dh.mean()), "vs_Rhi_ci95": [float(cih[0]), float(cih[1])],
            "p_vs_R1_le0": float((d1 <= 0).mean()), "p_vs_Rhi_le0": float((dh <= 0).mean()),
        }
        print(f"  {name}: acc {100*acc_of(routed, gold):.2f}%  "
              f"vs R1 {100*d1.mean():+.2f}pp CI [{100*ci1[0]:+.2f},{100*ci1[1]:+.2f}] "
              f"p(<=0)={((d1<=0).mean()):.3f} | "
              f"vs R{r_hi} {100*dh.mean():+.2f}pp CI [{100*cih[0]:+.2f},{100*cih[1]:+.2f}] "
              f"p(<=0)={((dh<=0).mean()):.3f}")

    # 4) 逐步路由：conf < t1 -> R2；若 R2 的 conf < t2 -> R4（阈值在训练半上网格搜索）
    print("\n== 逐步路由 conf< t1→R2, 再 conf< t2→R4 ==")
    sig2 = signal_values(probs[2], "maxprob")
    p1, p2, p4 = preds[1], preds[2], preds[4]
    c2 = confs[2]

    def route2(s1, s2, t1, t2, idx):
        out = []
        steps = []
        for i in idx:
            if s1[i] < t1:
                if s2[i] < t2:
                    out.append(p4[i]); steps.append(4)
                else:
                    out.append(p2[i]); steps.append(2)
            else:
                out.append(p1[i]); steps.append(1)
        return out, steps

    gains, steps_all = [], []
    for _ in range(args.splits):
        gs = groups[:]; rng.shuffle(gs)
        half = len(gs) // 2
        tg = set(gs[:half])
        tune_idx = [i for i in range(n) if video_id(ids[i]) in tg]
        eval_idx = [i for i in range(n) if video_id(ids[i]) not in tg]
        best = None
        lo1, hi1 = min(sig), max(sig)
        lo2, hi2 = min(c2), max(c2)
        for k1 in range(0, 21):
            t1 = lo1 + (hi1 - lo1) * k1 / 20
            for k2 in range(0, 21):
                t2 = lo2 + (hi2 - lo2) * k2 / 20
                p, st = route2(sig, c2, t1, t2, tune_idx)
                a = sum(p[j] == gold[tune_idx[j]] for j in range(len(tune_idx))) / len(tune_idx)
                if best is None or a > best[0]:
                    best = (a, t1, t2)
        _, t1, t2 = best
        p, st = route2(sig, c2, t1, t2, eval_idx)
        a = sum(p[j] == gold[eval_idx[j]] for j in range(len(eval_idx))) / len(eval_idx)
        gains.append(a - acc_of(p1, gold, eval_idx))
        steps_all.append(np.mean(st))
    gg = np.array(gains)
    print(f"  逐步路由 holdout gain vs R1 {100*gg.mean():+.2f}±{100*gg.std():.2f}pp "
          f"(win {100*(gg>0).mean():.0f}%)  avg steps {np.mean(steps_all):.2f}")
    results["stepwise"] = {"gain_vs_R1_mean": float(gg.mean()), "gain_vs_R1_sd": float(gg.std()),
                           "win": float((gg > 0).mean()), "avg_steps": float(np.mean(steps_all))}

    # 5) 逐题修正/破坏计数（R1 vs R4）
    fixed = [i for i in range(n) if preds[1][i] != gold[i] and preds[r_hi][i] == gold[i]]
    broken = [i for i in range(n) if preds[1][i] == gold[i] and preds[r_hi][i] != gold[i]]
    print(f"\n  R1→R4: 修正 {len(fixed)} 题，破坏 {len(broken)} 题，净 {len(fixed)-len(broken):+d}")
    results["fixed_broken"] = {"fixed": len(fixed), "broken": len(broken)}

    if args.out:
        Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[done] -> {args.out}")


if __name__ == "__main__":
    main()
