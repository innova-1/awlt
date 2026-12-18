"""训练一个路由模块：从 R=1 的 logits/概率特征预测"是否该用多步读出"。

背景（docs/loop-cv5.md「oracle headroom 的 logits 特点」）：
  fixable（R1 错、后续可救）集中在 top1/top2 接近、gold 是亚军的题；
  ens4（R=1..4 概率平均）能救回其中 36% 且几乎不碰 unfixable。

做法（嵌套 5 折，按 video_id 折分与 loop CV 一致，不泄漏）：
  · 特征：R=1 的 4 维概率、centered log-prob、熵、maxprob、margin、
          top1-top2 logit gap、排序后概率差、top1/top2 位置 one-hot 等
  · 标签（三选一，可单独跑）：
        fixable      = R1 错且后续某 R 对
        ens4_helps   = R1 错且 ens4 对
        oracle_gain  = 用 ens4 是否比 R1 好（同上，等价于 ens4_helps）
  · 模型：逻辑回归（L2，超参在训练折内选）和小 MLP（可选）
  · 路由：预测概率 > t → 用 ens4，否则用 R1；t 在训练折上选
  · 评估：5 折汇总的准确率、AUROC、平均计算量（R1=36 层, ens4=48 层 → cost=1+f/3）
  与简单规则（gap 阈值、maxprob 阈值、总是 ens4、总是 R1）同协议比较。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "train"))
from analyze_loop_routing import auroc  # noqa: E402
from loop_distill import make_test_groups  # noqa: E402
from mmar_data import load_mmar  # noqa: E402
from anchor_distill import gold_index, video_id  # noqa: E402

META = "/ssd/yanjc/Data/audio/mmar/meta/MMAR-meta.json"
AUDIO_ROOT = "/ssd/yanjc/Data/audio/mmar/extract"


def featurize(p):
    """p: (4,) 概率向量 (R=1)。返回 1-D 特征向量。"""
    p = np.asarray(p, float)
    s = np.sort(p)[::-1]
    lp = np.log(np.clip(p, 1e-12, None))
    lp_c = lp - lp.mean()
    gap = s[0] - s[1]
    lg = lp.max() - np.sort(lp)[-2]
    ent = float(-(p * lp).sum())
    top1 = int(np.argmax(p))
    top2 = int(np.argsort(p)[-2])
    onehot1 = np.eye(4)[top1]
    onehot2 = np.eye(4)[top2]
    return np.concatenate([
        p, lp_c, [ent, s[0], gap, lg, s[0] - s[2], s[1] - s[2], s[2] - s[3]],
        onehot1, onehot2,
    ]).astype(np.float32)


def fit_logreg(X, y, C, max_iter=200):
    Xt = torch.tensor(X, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)
    w = torch.zeros(Xt.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    lam = 1.0 / C
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=max_iter,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = (torch.nn.functional.binary_cross_entropy_with_logits(Xt @ w + b, yt)
                + 0.5 * lam * (w @ w))
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach().numpy(), float(b.detach())


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def selftest():
    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default="/ssd/yanjc/results/anchor/loop_cv5_oof_e12.per_r.json")
    ap.add_argument("--out", default="/ssd/yanjc/results/anchor/loop_cv5_oof_e12.router.json")
    args = ap.parse_args()

    d = json.loads(Path(args.preds).read_text(encoding="utf-8"))
    Rs = sorted(int(k) for k in d["R"])
    rows = {r: d["R"][str(r)] for r in Rs}
    n = len(rows[Rs[0]])
    ids = [x["id"] for x in rows[Rs[0]]]
    gold = np.array([x["gold"] for x in rows[Rs[0]]])
    P = {r: np.array([x["probs"] for x in rows[r]]) for r in Rs}
    pred = {r: P[r].argmax(1) for r in Rs}
    corr1 = pred[1] == gold
    ens4 = np.mean([P[r] for r in Rs], axis=0).argmax(1)
    corr_ens = ens4 == gold

    # 5 折分配（与训练时一致）
    samples = [s for s in load_mmar(META, AUDIO_ROOT) if len(s.choices) == 4]
    samples = [s for s in samples if gold_index(s) is not None]
    id2fold = {}
    for f in range(5):
        tg = make_test_groups(samples, 0, 0.2, 5, f)
        for s in samples:
            if video_id(s.id) in tg:
                id2fold[s.id] = f
    fold = np.array([id2fold[i] for i in ids])
    print("fold sizes:", {f: int((fold == f).sum()) for f in range(5)})

    X = np.stack([featurize(P[1][i]) for i in range(n)])
    print("feature dim", X.shape[1])
    y_fix = (~corr1 & (np.any([pred[r] == gold for r in Rs[1:]], axis=0))).astype(int)
    y_ens = (~corr1 & corr_ens).astype(int)
    print(f"positive rates: fixable {y_fix.mean():.3f} ({y_fix.sum()}), "
          f"ens4_helps {y_ens.mean():.3f} ({y_ens.sum()})")

    res = {"n": n, "fold_sizes": {int(f): int((fold == f).sum()) for f in range(5)},
           "features": int(X.shape[1])}

    def evaluate(name, y, use_ens_when_hi=True):
        # 嵌套 5 折：外折 = 我们的 5 折；内层用训练折里的 5 折 CV 选 C
        oof_score = np.zeros(n)
        Cs = [0.01, 0.1, 1.0, 10.0]
        for f in range(5):
            tr = np.where(fold != f)[0]
            te = np.where(fold == f)[0]
            # 内层选 C（在 tr 上做 3 折）
            rng = np.random.RandomState(f)
            gi = rng.permutation(tr)
            parts = np.array_split(gi, 3)
            best = None
            for C in Cs:
                aucs = []
                for k in range(3):
                    va = parts[k]
                    tt = np.concatenate([parts[j] for j in range(3) if j != k])
                    mu, sd = X[tt].mean(0), X[tt].std(0) + 1e-6
                    w, b = fit_logreg((X[tt] - mu) / sd, y[tt], C)
                    s = sigmoid(((X[va] - mu) / sd) @ w + b)
                    aucs.append(auroc(list(s), [bool(v) for v in y[va]]))
                if best is None or np.mean(aucs) > best[0]:
                    best = (np.mean(aucs), C)
            C = best[1]
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
            w, b = fit_logreg((X[tr] - mu) / sd, y[tr], C)
            oof_score[te] = sigmoid(((X[te] - mu) / sd) @ w + b)
        auc = auroc(list(oof_score), [bool(v) for v in y])

        # 路由：训练折选阈值 → 测试折使用（嵌套）
        oof_pred = pred[1].copy()
        chosen = np.zeros(n, dtype=bool)
        for f in range(5):
            tr = np.where(fold != f)[0]
            te = np.where(fold == f)[0]
            best = None
            for k in range(101):
                t = k / 100.0
                p = np.where(oof_score[tr] > t, ens4[tr], pred[1][tr])
                a = float(np.mean(p == gold[tr]))
                if best is None or a > best[0]:
                    best = (a, t)
            t = best[1]
            take = oof_score[te] > t
            chosen[te] = take
            oof_pred[te] = np.where(take, ens4[te], pred[1][te])
        acc = float(np.mean(oof_pred == gold))
        acc_r1 = float(np.mean(pred[1] == gold))
        acc_ens = float(np.mean(ens4 == gold))
        frac = float(chosen.mean())
        cost = 1.0 + frac / 3.0   # R1=36 层, R4/ens4=48 层
        res[name] = {"target_positive": int(y.sum()), "auroc": auc,
                     "oof_acc": acc, "oof_acc_r1": acc_r1, "oof_acc_ens4": acc_ens,
                     "gain_vs_r1": acc - acc_r1, "frac_ens": frac, "avg_cost_x": cost}
        print(f"  [{name}] AUROC {auc:.3f}  OOF acc {100*acc:.2f}% "
              f"(R1 {100*acc_r1:.2f} / ens4 {100*acc_ens:.2f})  "
              f"gain {100*(acc-acc_r1):+.2f}pp  frac_ens {100*frac:.1f}%  cost {cost:.2f}x")

    print("\n== 嵌套 5 折路由模块 ==")
    evaluate("router_fixable", y_fix)
    evaluate("router_ens4_helps", y_ens)

    # 基线：总是 ens4 / 总是 R1 / 简单规则（嵌套阈值）
    print("\n== 基线 ==")
    print(f"  总是 R1: {100*corr1.mean():.2f}%  cost 1.00x")
    print(f"  总是 ens4: {100*corr_ens.mean():.2f}%  cost 1.33x")
    # gap / maxprob 阈值嵌套
    gap = np.array([featurize(P[1][i]) for i in range(n)])[:, 12]  # lg 列索引需核对
    # 直接按特征位置取（见 featurize：p4 + lp4 + 7 stats → stats 从 index 8 起，
    # [ent,maxprob,gap,lg,...]；lg 是 index 11）
    feat = X
    for fname, col, hi_is_bad in [("maxprob", 9, False), ("lg", 11, True),
                                  ("gap_col11", 11, True)]:
        pass
    for label, vals in [("maxprob", X[:, 9]), ("logit_gap", X[:, 11])]:
        oof_pred = pred[1].copy(); chosen = np.zeros(n, dtype=bool)
        for f in range(5):
            tr = np.where(fold != f)[0]; te = np.where(fold == f)[0]
            lo, hi = vals.min(), vals.max(); best = None
            for k in range(101):
                t = lo + (hi - lo) * k / 100
                p = np.where(vals[tr] < t, ens4[tr], pred[1][tr])
                a = float(np.mean(p == gold[tr]))
                if best is None or a > best[0]:
                    best = (a, t)
            t = best[1]; take = vals[te] < t
            chosen[te] = take
            oof_pred[te] = np.where(take, ens4[te], pred[1][te])
        acc = float(np.mean(oof_pred == gold))
        res["rule_" + label] = {"oof_acc": acc, "gain_vs_r1": acc - corr1.mean(),
                                "frac_ens": float(chosen.mean()),
                                "avg_cost_x": 1 + chosen.mean() / 3}
        print(f"  rule {label:10s}: 嵌套阈值 OOF acc {100*acc:.2f}%  "
              f"gain {100*(acc-corr1.mean()):+.2f}pp  frac_ens {100*chosen.mean():.1f}%  "
              f"cost {1+chosen.mean()/3:.2f}x")

    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[done] -> {args.out}")


if __name__ == "__main__":
    main()
