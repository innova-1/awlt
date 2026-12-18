"""在 812 条 5 折 OOF 上搜索更好的路由信号。

核心假设（用户提出）：R=1 的选项概率比较平均 → 需要多迭代；否则直接输出。

做三件事：
  1. 条件分析：按 R=1 的"平坦程度"分箱，看每箱里 R1/R2/R3/R4 的准确率，
     以及"多算修正了多少、破坏了多少"——检验平坦的题是否真的能从多算中受益。
  2. 信号评估：对各候选信号算
       · AUROC(答对)              ：能否区分对错
       · AUROC(多算有用)           ：能否区分"R1 错且后续某 R 对"
       · 风险-覆盖曲线
  3. 路由评估（诚实留出）：
       · 单阈值：信号低 → 换 R_target
       · 顺序路由：每一步看当前 R 的概率是否仍平均，决定继续还是停
       · 200 次按 video_id 半切（调阈值→评估），报告 holdout 增益与胜率
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
from analyze_loop_routing import auroc, risk_coverage  # noqa: E402


def video_id(sid: str) -> str:
    parts = sid.rsplit("_", 2)
    return parts[0] if len(parts) == 3 else sid


def entropy(p):
    return -sum(x * math.log(max(x, 1e-12)) for x in p)


def signal_from_probs(probs, name):
    p = np.sort(probs)[::-1]
    if name == "maxprob":
        return float(p[0])
    if name == "neg_entropy":
        return float(-entropy(probs))
    if name == "margin":
        return float(p[0] - p[1])
    if name == "norm_margin":
        return float((p[0] - p[1]) / max(p[0] + p[1], 1e-12))
    if name == "top2_mass":
        return float(p[0] + p[1])
    if name == "neg_var":
        return float(-sum((x - 0.25) ** 2 for x in probs))
    if name == "ratio":
        return float(p[0] / max(p[1], 1e-12))
    if name == "minprob":
        return float(p[-1])
    raise ValueError(name)


def make_signal_rows(rows, r, name):
    """rows: list of per-question dicts (with probs). 返回信号列表。"""
    return [signal_from_probs(row["probs"], name) for row in rows]


def acc(preds, gold, idx=None):
    if idx is None:
        idx = range(len(gold))
    return sum(preds[i] == gold[i] for i in idx) / len(idx)


def tune_thresh(sig, pred1, pred_hi, gold, idx):
    lo, hi = min(sig), max(sig)
    span = hi - lo if hi > lo else 1.0
    best = None
    for k in range(101):
        t = lo + span * k / 100.0
        p = [pred_hi[i] if sig[i] < t else pred1[i] for i in range(len(sig))]
        a = acc(p, gold, idx)
        if best is None or a > best[0]:
            best = (a, t)
    return best[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default="/ssd/yanjc/results/anchor/loop_cv5_oof_e12.per_r.json")
    ap.add_argument("--splits", type=int, default=200)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    d = json.loads(Path(args.preds).read_text(encoding="utf-8"))
    Rs = sorted(int(k) for k in d["R"])
    by_r = {r: d["R"][str(r)] for r in Rs}
    n = len(by_r[Rs[0]])
    ids = [row["id"] for row in by_r[Rs[0]]]
    gold = [row["gold"] for row in by_r[Rs[0]]]
    preds = {r: [row["pred"] for row in by_r[r]] for r in Rs}
    probs = {r: [row["probs"] for row in by_r[r]] for r in Rs}
    print(f"== {args.preds} n={n} ==")
    for r in Rs:
        print(f"  R={r}: acc {100*acc(preds[r], gold):.2f}%")

    out = {"n": n, "acc": {r: acc(preds[r], gold) for r in Rs}, "bins": {},
           "signals": {}, "routing": {}}

    # ---------- 1. 条件分析：按 R=1 的 maxprob / 负熵 分箱 ----------
    for sig_name in ["maxprob", "neg_entropy"]:
        s = make_signal_rows(by_r[1], 1, sig_name)
        order = np.argsort(s)
        bins = np.array_split(order, 5)
        print(f"\n== 按 R=1 {sig_name} 五等分 ==")
        rows_out = []
        for bi, b in enumerate(bins):
            b = list(b)
            a = {r: acc(preds[r], gold, b) for r in Rs}
            fixed = sum(1 for i in b if preds[1][i] != gold[i] and preds[4][i] == gold[i])
            broken = sum(1 for i in b if preds[1][i] == gold[i] and preds[4][i] != gold[i])
            rng_of = (min(s[i] for i in b), max(s[i] for i in b))
            print(f"  bin{bi} n={len(b):3d} [{rng_of[0]:.2f},{rng_of[1]:.2f}]  "
                  + "  ".join(f"R{r} {100*a[r]:.1f}" for r in Rs)
                  + f"  R1→R4 修正 {fixed} 破坏 {broken}")
            rows_out.append({"bin": bi, "n": len(b), "range": list(rng_of),
                             "acc": {str(r): a[r] for r in Rs},
                             "fixed": fixed, "broken": broken})
        out["bins"][sig_name] = rows_out

    # ---------- 2. 信号评估 ----------
    r_hi = Rs[-1]
    # 目标：R1 错而 R_hi 对（多算有用）
    benefit = [int(preds[1][i] != gold[i] and preds[r_hi][i] == gold[i]) for i in range(n)]
    corr1 = [bool(preds[1][i] == gold[i]) for i in range(n)]
    print(f"\n== 信号评估（n={n}，多算有用正例 {sum(benefit)}）==")
    sig_names = ["maxprob", "neg_entropy", "margin", "norm_margin", "top2_mass",
                 "neg_var", "ratio", "minprob"]
    sigs = {}
    for name in sig_names:
        s = make_signal_rows(by_r[1], 1, name)
        sigs[name] = s
        a_corr = auroc(s, corr1)
        a_ben = auroc(s, [bool(x) for x in benefit])
        out["signals"][name] = {"auroc_correct_R1": a_corr, "auroc_benefit_R1toR4": a_ben}
        print(f"  {name:12s} AUROC(答对) {a_corr:.3f}   AUROC(多算有用) {a_ben:.3f}")

    # 跨 R 的一致性信号（需要跑 R=1 和 R=2 才能算）
    disagree12 = [int(preds[1][i] != preds[2][i]) for i in range(n)]
    l1_12 = [sum(abs(probs[1][i][j] - probs[2][i][j]) for j in range(4)) for i in range(n)]
    out["signals"]["disagree_R1_R2"] = {"auroc_correct_R1": auroc(disagree12, corr1),
                                        "auroc_benefit_R1toR4": auroc(disagree12, [bool(x) for x in benefit])}
    print(f"  disagree12   AUROC(答对) {out['signals']['disagree_R1_R2']['auroc_correct_R1']:.3f}   "
          f"AUROC(多算有用) {out['signals']['disagree_R1_R2']['auroc_benefit_R1toR4']:.3f}")

    # ---------- 3. 路由评估（诚实留出半切，按 video_id 分组）----------
    rng = random.Random(0)
    groups = sorted({video_id(x) for x in ids})
    print(f"\n== 路由评估（{args.splits} 次半切调阈值→评估，目标 R={r_hi}）==")
    for name in sig_names:
        s = sigs[name]
        gains, steps = [], []
        for _ in range(args.splits):
            gs = groups[:]; rng.shuffle(gs)
            half = len(gs) // 2
            tg = set(gs[:half])
            ti = [i for i in range(n) if video_id(ids[i]) in tg]
            ei = [i for i in range(n) if video_id(ids[i]) not in tg]
            t = tune_thresh(s, preds[1], preds[r_hi], gold, ti)
            p = [preds[r_hi][i] if s[i] < t else preds[1][i] for i in range(n)]
            gains.append(acc(p, gold, ei) - acc(preds[1], gold, ei))
            steps.append(1 + (r_hi - 1) * sum(1 for i in ei if s[i] < t) / len(ei))
        g = np.array(gains)
        out["routing"][f"{name}->R{r_hi}"] = {
            "gain_mean": float(g.mean()), "gain_sd": float(g.std()),
            "win": float((g > 0).mean()), "steps": float(np.mean(steps))}
        print(f"  {name:12s} holdout gain vs R1 {100*g.mean():+.2f}±{100*g.std():.2f}pp "
              f"胜率 {100*(g>0).mean():.0f}%  steps {np.mean(steps):.2f}")

    # 顺序路由：先跑 R1，若 S(R1) 低 → 跑 R2；若 S(R2) 仍低 → 跑 R4
    print("\n== 顺序路由：低置信度逐级加算（阈值在训练半上网格搜索）==")
    for name in ["maxprob", "neg_entropy"]:
        s1 = sigs[name]
        s2 = make_signal_rows(by_r[2], 2, name)
        gains, steps = [], []
        for _ in range(args.splits):
            gs = groups[:]; rng.shuffle(gs)
            tg = set(gs[:len(gs) // 2])
            ti = [i for i in range(n) if video_id(ids[i]) in tg]
            ei = [i for i in range(n) if video_id(ids[i]) not in tg]
            lo1, hi1 = min(s1), max(s1); lo2, hi2 = min(s2), max(s2)
            best = None
            for k1 in range(0, 11):
                t1 = lo1 + (hi1 - lo1) * k1 / 10
                for k2 in range(0, 11):
                    t2 = lo2 + (hi2 - lo2) * k2 / 10
                    p = []
                    for i in ti:
                        if s1[i] < t1:
                            p.append(preds[4][i] if s2[i] < t2 else preds[2][i])
                        else:
                            p.append(preds[1][i])
                    a = sum(p[j] == gold[ti[j]] for j in range(len(ti))) / len(ti)
                    if best is None or a > best[0]:
                        best = (a, t1, t2)
            _, t1, t2 = best
            p = []
            st = []
            for i in ei:
                if s1[i] < t1:
                    if s2[i] < t2:
                        p.append(preds[4][i]); st.append(4)
                    else:
                        p.append(preds[2][i]); st.append(2)
                else:
                    p.append(preds[1][i]); st.append(1)
            gains.append(sum(p[j] == gold[ei[j]] for j in range(len(ei))) / len(ei)
                         - acc(preds[1], gold, ei))
            steps.append(float(np.mean(st)))
        g = np.array(gains)
        out["routing"][f"seq_{name}_R1_R2_R4"] = {
            "gain_mean": float(g.mean()), "gain_sd": float(g.std()),
            "win": float((g > 0).mean()), "steps": float(np.mean(steps))}
        print(f"  seq {name:12s} holdout gain vs R1 {100*g.mean():+.2f}±{100*g.std():.2f}pp "
              f"胜率 {100*(g>0).mean():.0f}%  steps {np.mean(steps):.2f}")

    if args.out:
        Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n[done] -> {args.out}")


if __name__ == "__main__":
    main()
