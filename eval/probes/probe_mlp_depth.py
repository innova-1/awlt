"""探针：在低置信度子集上，非线性读出能否超过线性读出。

动机：宽度（多顺序重读）已经证明救不了低置信度题；深度（隐状态回灌再算）是另一个轴。
在真正实现回灌之前，先问一个更便宜的问题：**同一个隐状态 h，换一个更强的非线性映射，
能不能多榨出信息？** 如果连 2–3 层 MLP 都压不动线性探针，那么对 h 做迭代式精化
大概也没有空间——迭代本质上也是在 h 上做非线性变换。

数据：/tmp/bias/hidden.npz（811 道四选一，读出位置的 4096 维隐状态 + 标签 + 读出概率）。

比较（同一套 5 折划分）：
  · 线性：PCA 到 d 维后做岭回归
  · MLP：同样的 d 维表示，2 层（d→64→4），dropout + 权重衰减

用法：
  python eval/probes/probe_mlp_depth.py --low-frac 0.3
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def pca_fit(X, d):
    mu = X.mean(0)
    Xc = X - mu
    _, _, vt = np.linalg.svd(Xc, full_matrices=False)
    return mu, vt[:d].T


def ridge_predict(Xtr, ytr, Xte, n_cls, lam=1.0):
    K = Xtr @ Xtr.T
    K[np.diag_indices_from(K)] += lam
    a = np.linalg.solve(K, np.eye(n_cls)[ytr])
    return np.argmax((Xte @ Xtr.T) @ a, axis=1)


class MLP(nn.Module):
    def __init__(self, d, n_cls, hidden=64, p=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(p),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(p),
            nn.Linear(hidden, n_cls),
        )

    def forward(self, x):
        return self.net(x)


def train_mlp(Xtr, ytr, Xte, n_cls, d, epochs=300, seed=0):
    torch.manual_seed(seed)
    m = MLP(d, n_cls)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-2)
    xt = torch.tensor(Xtr, dtype=torch.float32)
    yt = torch.tensor(ytr, dtype=torch.long)
    for _ in range(epochs):
        opt.zero_grad()
        loss = F.cross_entropy(m(xt), yt)
        loss.backward()
        opt.step()
    with torch.no_grad():
        return m(torch.tensor(Xte, dtype=torch.float32)).argmax(1).numpy()


def cv(H, y, idx, dim, folds=5, seed=0):
    rng = np.random.RandomState(seed)
    order = rng.permutation(len(idx))
    parts = [idx[order[i::folds]] for i in range(folds)]
    lin_ok = mlp_ok = 0
    for test in parts:
        train = np.setdiff1d(idx, test)
        mu, P = pca_fit(H[train], dim)
        Htr, Hte = (H[train] - mu) @ P, (H[test] - mu) @ P
        mu2, sd2 = Htr.mean(0), Htr.std(0) + 1e-6
        Htr = (Htr - mu2) / sd2
        Hte = (Hte - mu2) / sd2
        lin_ok += np.sum(ridge_predict(Htr, y[train], Hte, 4) == y[test])
        mlp_ok += np.sum(train_mlp(Htr, y[train], Hte, 4, dim) == y[test])
    return lin_ok / len(idx), mlp_ok / len(idx)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="/tmp/bias/hidden.npz")
    ap.add_argument("--low-frac", type=float, default=0.3)
    ap.add_argument("--dims", type=int, nargs="+", default=[16, 32, 64])
    args = ap.parse_args()

    z = np.load(Path(args.cache), allow_pickle=True)
    H, y, probs, k = z["H"], z["y"], z["probs"], z["k"]
    sel = k == 4
    H, y, probs = H[sel], y[sel], probs[sel]
    conf = probs[:, :4].max(1)
    # 先按模型自己的读出定义"低置信度"
    order = np.argsort(conf)
    n_low = int(len(order) * args.low_frac)
    low = order[:n_low]

    print(f"四选一 {len(y)} 道；低置信度（最低 {100*args.low_frac:.0f}%）{n_low} 道")
    print(f"  该子集上模型自带读出的准确率："
          f"{100*np.mean(probs[low, :4].argmax(1) == y[low]):.2f}%")
    print(f"  全量上模型自带读出：{100*np.mean(probs[:, :4].argmax(1) == y):.2f}%\n")

    for tag, idx in (("低置信度子集", low), ("全量", np.arange(len(y)))):
        print(f"=== {tag}（n={len(idx)}）")
        print("| 表示维度 | 线性 | MLP(2层,64) | 差 |")
        print("|---:|---:|---:|---:|")
        for d in args.dims:
            lin, mlp = cv(H, y, idx, d)
            print(f"| {d} | {100*lin:.2f}% | {100*mlp:.2f}% | {100*(mlp-lin):+.2f}pp |")
        print()


if __name__ == "__main__":
    main()
