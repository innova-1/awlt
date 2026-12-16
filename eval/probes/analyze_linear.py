"""分析 probe_linear.py 缓存的隐状态：不同表示维度下，"重学标签行"能到多少。

为什么要做维度扫描：h 是 4096 维，而 k=4 的题只有约 700 道，直接拟合四行会欠定，
结果反映的是样本量而不是"预训练四行是否次优"。因此这里把 PCA 放进每一折内部
（只用训练折拟合，再变换测试折），逐档降维比较。

判据：如果学到的四行在**任何**维度下都不超过模型自带四行，说明预训练那四行
已经接近线性天花板，换标签 token 只能改先验、改不了准确率。
反之则说明有空间。

用法：
  python eval/probes/analyze_linear.py --cache /tmp/bias/hidden.npz
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def ridge_dual(Xtr, Y, lam):
    """对偶形式：W = Xᵀ(XXᵀ+λI)⁻¹Y。

    这里 n（约 700）远小于 d（4097），对偶解只需 n×n 的矩阵求逆，
    原生形式要做 d×d，单次就要几十秒。
    """
    K = Xtr @ Xtr.T
    K[np.diag_indices_from(K)] += lam
    return np.linalg.solve(K, Y)   # 返回 α，预测用 Xte @ Xtrᵀ @ α


def pca_fit(X, d):
    mu = X.mean(0)
    Xc = X - mu
    # 用 SVD 取前 d 个主方向
    _, _, vt = np.linalg.svd(Xc, full_matrices=False)
    return mu, vt[:d].T


def cv_ridge(H, y, n_cls, lam, folds, rng=None, dim=None):
    # 固定折：所有配置用同一套划分，否则 λ 与维度之间的差异会混进折的噪声
    idx = np.random.RandomState(0).permutation(len(y))
    parts = [idx[i::folds] for i in range(folds)]
    pred = np.zeros(len(y), dtype=int)
    for test in parts:
        train = np.setdiff1d(np.arange(len(y)), test)
        Htr, Hte = H[train], H[test]
        if dim is not None and dim < H.shape[1]:
            mu, P = pca_fit(Htr, dim)
            Htr, Hte = (Htr - mu) @ P, (Hte - mu) @ P
        mu2, sd2 = Htr.mean(0), Htr.std(0) + 1e-6
        Xtr = np.concatenate([(Htr - mu2) / sd2, np.ones((len(Htr), 1))], axis=1)
        Xte = np.concatenate([(Hte - mu2) / sd2, np.ones((len(Hte), 1))], axis=1)
        alpha = ridge_dual(Xtr, np.eye(n_cls)[y[train]], lam)
        pred[test] = np.argmax((Xte @ Xtr.T) @ alpha, axis=1)
    return float((pred == y).mean()), pred


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="/tmp/bias/hidden.npz")
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()

    z = np.load(Path(args.cache), allow_pickle=True)
    H, y, probs, k_arr = z["H"], z["y"], z["probs"], z["k"]
    sel = k_arr == 4
    H, y, probs = H[sel], y[sel], probs[sel]
    print(f"k=4 的题：{len(y)} 道，隐状态 {H.shape[1]} 维\n")

    model_pred = probs[:, :4].argmax(axis=1)
    model_acc = float((model_pred == y).mean())
    print(f"模型自带 A–D 四行：{100*model_acc:.2f}%\n")
    print("| 表示维度 | 最好的 λ | 学到的四行 | 与模型一致率 |")
    print("|---:|---:|---:|---:|")

    for dim in (8, 16, 32, 64, 128, 256, None):
        best = (0.0, None, None)
        for lam in (0.1, 1.0, 10.0, 100.0, 1000.0, 1e4):
            acc, pred = cv_ridge(H, y, 4, lam, args.folds, dim=dim)
            if acc > best[0]:
                best = (acc, lam, pred)
        acc, lam, pred = best
        agree = float((pred == model_pred).mean())
        print(f"| {'全 4096' if dim is None else dim} | {lam:g} | {100*acc:.2f}% | {100*agree:.1f}% |")


if __name__ == "__main__":
    main()
