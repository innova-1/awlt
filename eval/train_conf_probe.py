"""在训练集上训练隐状态置信度探针，并在留出集上评估（对比 max-prob 信号）。

输入：eval/extract_loop_hidden.py 的 .hidden.pt
  train/test 各条含 gold 与每个 R 的 {h (4096), probs (4)}。

探针（全部在 train 上做 5 折 CV 选超参，再在 test 上评一次）：
  · conf_R{r}:  逻辑回归 h_r -> 是否答对（R=r 的预测）
  · adv_1_4:    逻辑回归 h_1 -> 是否是"R1 错且 R4 对"（多算有用的题）
  · conf4_from1: 逻辑回归 h_1 -> R4 是否答对
  · 4 类线性探针 h_r -> gold（置信度 = max softmax）

评估：AUROC / Brier / ECE；以及把探针分数当路由信号的 accuracy-vs-steps。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
from analyze_loop_routing import auroc, ece, risk_coverage, entropy  # noqa: E402


def feats(rows, r, mode="l2"):
    X = np.stack([row["R"][str(r)]["h"].float().numpy() for row in rows]).astype(np.float32)
    if mode == "l2":
        X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
    elif mode == "std":
        mu = X.mean(0, keepdims=True)
        sd = X.std(0, keepdims=True) + 1e-6
        X = (X - mu) / sd
    return X


def probs_of(rows, r):
    return np.stack([np.array(row["R"][str(r)]["probs"], dtype=np.float32) for row in rows])


def labels_of(rows, r):
    return np.array([int(int(np.argmax(row["R"][str(r)]["probs"])) == row["gold"]) for row in rows])


def fit_logreg(X, y, C, max_iter=200):
    """L2 逻辑回归（torch LBFGS）。C 是正则强度的倒数（sklearn 约定）。"""
    Xt = torch.tensor(X, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)
    d = Xt.shape[1]
    w = torch.zeros(d, requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    lam = 1.0 / C
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        logit = Xt @ w + b
        loss = (torch.nn.functional.binary_cross_entropy_with_logits(logit, yt)
                + 0.5 * lam * (w @ w))
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach().numpy(), float(b.detach())


def predict_logit(X, w, b):
    return X @ w + b


def cv_logreg(X, y, Cs=(0.01, 0.1, 1.0, 10.0), folds=5, seed=0):
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(y))
    fold_ids = np.array_split(idx, folds)
    best = None
    for C in Cs:
        aucs = []
        for k in range(folds):
            val = fold_ids[k]
            tr = np.concatenate([fold_ids[j] for j in range(folds) if j != k])
            w, b = fit_logreg(X[tr], y[tr], C)
            s = predict_logit(X[val], w, b)
            aucs.append(auroc(list(s), [bool(v) for v in y[val]]))
        m = float(np.mean(aucs))
        if best is None or m > best[0]:
            best = (m, C)
    return best[1], best[0]


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    d = torch.load(args.hidden, map_location="cpu", weights_only=False)
    train, test = d["train"], d["test"]
    Rs = sorted(int(r) for r in train[0]["R"])
    print(f"[data] train {len(train)}  test {len(test)}  R={Rs}")

    res = {"n_train": len(train), "n_test": len(test), "R": Rs, "signals": {}}
    test_gold = np.array([row["gold"] for row in test])

    def report_signal(name, score, labels):
        a = auroc(list(score), [bool(v) for v in labels])
        res["signals"][name] = {"auroc": a}
        print(f"  {name:28s} AUROC {a:.3f}")
        return a

    # ---- 基线信号（test 上直接算）----
    print("\n== 基线置信信号（test）==")
    for r in Rs:
        P = probs_of(test, r)
        lab = labels_of(test, r)
        sp = np.sort(P, axis=1)
        maxp = P.max(1)
        margin = sp[:, -1] - sp[:, -2]
        negent = np.array([-entropy(p) for p in P])
        report_signal(f"R{r}_maxprob", maxp, lab)
        report_signal(f"R{r}_margin", margin, lab)
        report_signal(f"R{r}_neg_entropy", negent, lab)

    # ---- 隐状态探针（train 拟合，test 评）----
    print("\n== 隐状态置信探针 ==")
    probe_scores = {}
    for r in Rs:
        for mode in ["l2", "std"]:
            Xtr = feats(train, r, mode)
            Xte = feats(test, r, mode)
            ytr = labels_of(train, r)
            yte = labels_of(test, r)
            C, cvauc = cv_logreg(Xtr, ytr)
            w, b = fit_logreg(Xtr, ytr, C)
            s = sigmoid(predict_logit(Xte, w, b))
            a = auroc(list(s), [bool(v) for v in yte])
            key = f"probe_conf_R{r}_{mode}"
            res["signals"][key] = {"auroc": a, "C": C, "cv_auroc": cvauc}
            print(f"  {key:28s} AUROC {a:.3f}  (CV {cvauc:.3f}, C={C})")
            if mode == "l2":
                probe_scores[r] = s

    # ---- 优势探针：h_1 -> 多算是否有用（R4 对且 R1 错）----
    if 1 in Rs and max(Rs) in Rs:
        r_hi = max(Rs)
        y_adv = np.array([int((np.argmax(train[i]["R"][str(r_hi)]["probs"]) == train[i]["gold"])
                              and (np.argmax(train[i]["R"]["1"]["probs"]) != train[i]["gold"]))
                          for i in range(len(train))])
        print(f"\n[adv] train 中 R1错&R{r_hi}对: {y_adv.sum()}/{len(y_adv)}")
        Xtr = feats(train, 1, "l2"); Xte = feats(test, 1, "l2")
        if y_adv.sum() >= 5:
            C, cvauc = cv_logreg(Xtr, y_adv)
            w, b = fit_logreg(Xtr, y_adv, C)
            s = sigmoid(predict_logit(Xte, w, b))
            y_adv_te = np.array([int((np.argmax(test[i]["R"][str(r_hi)]["probs"]) == test[i]["gold"])
                                      and (np.argmax(test[i]["R"]["1"]["probs"]) != test[i]["gold"]))
                                  for i in range(len(test))])
            a = auroc(list(s), [bool(v) for v in y_adv_te])
            res["signals"]["probe_adv_1_to_hi"] = {"auroc": a, "C": C, "cv_auroc": cvauc}
            print(f"  probe_adv_1_to_hi            AUROC {a:.3f}  (CV {cvauc:.3f}, C={C})  "
                  f"test 正例 {y_adv_te.sum()}")
            probe_scores["adv"] = s

        # h_1 -> R_hi 是否答对
        Xtr = feats(train, 1, "l2"); Xte = feats(test, 1, "l2")
        ytr = labels_of(train, r_hi); yte = labels_of(test, r_hi)
        C, cvauc = cv_logreg(Xtr, ytr)
        w, b = fit_logreg(Xtr, ytr, C)
        s = sigmoid(predict_logit(Xte, w, b))
        a = auroc(list(s), [bool(v) for v in yte])
        res["signals"]["probe_conf_hi_from_h1"] = {"auroc": a, "C": C, "cv_auroc": cvauc}
        print(f"  probe_conf_hi_from_h1        AUROC {a:.3f}  (CV {cvauc:.3f}, C={C})")
        probe_scores["hi_from_1"] = s

    # ---- 路由评估：probe score 低 -> 用 R_hi ----
    print("\n== 路由评估（test）：信号低 → 换更大 R ==")
    r_hi = max(Rs)
    pred1 = np.array([int(np.argmax(row["R"]["1"]["probs"])) for row in test])
    pred_hi = np.array([int(np.argmax(row["R"][str(r_hi)]["probs"])) for row in test])
    for name, s in list(probe_scores.items()):
        if name == "adv":
            continue
        key = (f"probe_conf_R{name}_l2" if isinstance(name, int)
               else ("probe_conf_hi_from_h1" if name == "hi_from_1" else name))
        # 高置信度留 R1，低置信度换 R_hi（probe_conf 语义：score 高=答对概率高）
        lo, hi = float(s.min()), float(s.max())
        best = None
        for k in range(0, 101):
            t = lo + (hi - lo) * k / 100.0
            p = np.where(s < t, pred_hi, pred1)
            acc = float((p == test_gold).mean())
            steps = 1 + (r_hi - 1) * float((s < t).mean())
            if best is None or acc > best[0]:
                best = (acc, t, steps)
        res["signals"][key]["routing_best"] = {"acc": best[0], "threshold": best[1],
                                               "avg_steps": best[2]}
        print(f"  {key:28s} best acc {100*best[0]:.2f}%  steps {best[2]:.2f}")
    acc1 = float((pred1 == test_gold).mean())
    acchi = float((pred_hi == test_gold).mean())
    print(f"  参考: R1 {100*acc1:.2f}%  R{r_hi} {100*acchi:.2f}%")

    if args.out:
        Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[done] -> {args.out}")


if __name__ == "__main__":
    main()
