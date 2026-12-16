"""探针：在同一批隐状态上重新学一组"标签行"，看预训练的 A–D 四行是否次优。

读出的本质是 `logit_j = w_j · h`，只有四行权重。所以"训练一批新的选项 token"
在冻结主干的极限下 = **在同一批 h 上换四行权重**。这个探针把两件事分开：

  · 直流偏置：每个 w_j 的常数项（已证明去掉没有收益）
  · 权重方向：w_j 指向哪里（本探针要测的）

做法：每道题取读出位置的隐状态 h（4096 维），用岭回归拟合 one-hot 目标，
5 折交叉验证。学出来的分类器与模型自带的四行在同一批题、同一批 h 上比较。

注意这不是可上线的方法（它用到了金标），而是**上限估计**：如果学出来的权重
明显更好，说明换标签 token / 微调输出层有空间；若打平，说明预训练四行已接近
线性天花板，换 token 只能改先验、改不了准确率。

用法：
  CUDA_VISIBLE_DEVICES=1 python eval/probes/probe_linear.py --limit 1000 \
    --cache /tmp/bias/hidden.npz
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))

from adapters import Salmonn2Adapter  # noqa: E402
from mmar_data import load_mmar  # noqa: E402
from prompts import build_prompt  # noqa: E402
from readout import resolve_label_ids  # noqa: E402

META = "/ssd/yanjc/Data/audio/mmar/meta/MMAR-meta.json"
AUDIO_ROOT = "/ssd/yanjc/Data/audio/mmar/extract"


def ridge_fit(X: np.ndarray, Y: np.ndarray, lam: float) -> np.ndarray:
    """闭式解 W = (XᵀX + λI)⁻¹ XᵀY。X 已带偏置列。"""
    A = X.T @ X
    A[np.diag_indices_from(A)] += lam
    return np.linalg.solve(A, X.T @ Y)


def kfold_indices(n: int, k: int, rng: np.random.RandomState):
    idx = rng.permutation(n)
    return [idx[i::k] for i in range(k)]


def cross_val(X: np.ndarray, y: np.ndarray, n_cls: int, lam: float,
              folds: int, rng) -> tuple[float, np.ndarray]:
    pred = np.zeros(len(y), dtype=int)
    for test in kfold_indices(len(y), folds, rng):
        train = np.setdiff1d(np.arange(len(y)), test)
        Y = np.eye(n_cls)[y[train]]
        W = ridge_fit(X[train], Y, lam)
        pred[test] = np.argmax(X[test] @ W, axis=1)
    return float((pred == y).mean()), pred


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default="/ssd/yanjc/models/SALMONN-2-8B")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--cache", default="/tmp/bias/hidden.npz")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--only4", action="store_true", default=True,
                    help="只用 4 选项题，保证类别数一致")
    args = ap.parse_args()

    cache = Path(args.cache)
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        H, y, probs, k_arr = z["H"], z["y"], z["probs"], z["k"]
        print(f"[cache] 读取 {len(y)} 条")
    else:
        adapter = Salmonn2Adapter(args.model_path, device=args.device, dtype="bfloat16")
        adapter.load()
        label_ids = resolve_label_ids(adapter.processor.tokenizer, 8)

        samples = load_mmar(META, AUDIO_ROOT, limit=args.limit)
        Hs, ys, ps, ks = [], [], [], []
        for i, s in enumerate(samples, 1):
            k = len(s.choices)
            if not 2 <= k <= 6:
                continue
            try:
                gold_i = s.choices.index(s.answer)
            except ValueError:
                continue
            prompt = build_prompt(s.question, s.choices, "letter_text")
            pr, h = adapter.readout_with_hidden(s.audio, prompt, label_ids[:k])
            Hs.append(h.astype(np.float32))
            ps.append(np.array(pr, dtype=np.float32))
            ys.append(gold_i)
            ks.append(k)
            if i % 50 == 0:
                print(f"  {i}/{len(samples)} ...", flush=True)
        H = np.stack(Hs); y = np.array(ys); k_arr = np.array(ks)
        probs = np.zeros((len(ys), 8), dtype=np.float32)
        for i, p in enumerate(ps):
            probs[i, :len(p)] = p
        np.savez(cache, H=H, y=y, probs=probs, k=k_arr)
        print(f"[cache] 写入 {len(y)} 条 -> {cache}")

    if args.only4:
        sel = k_arr == 4
        H, y, probs = H[sel], y[sel], probs[sel]
    print(f"\n用于比较：{len(y)} 题（k=4）")

    # 模型自带四行的准确率（同一批题）
    model_pred = probs[:, :4].argmax(axis=1)
    model_acc = float((model_pred == y).mean())
    print(f"模型自带 A–D 四行：{100*model_acc:.2f}%")

    # 归一化特征，加偏置列
    mu, sd = H.mean(0), H.std(0) + 1e-6
    X = np.concatenate([(H - mu) / sd, np.ones((len(H), 1), dtype=np.float32)], axis=1)

    rng = np.random.RandomState(0)
    for lam in (0.1, 1.0, 10.0, 100.0, 1000.0, 1e4):
        acc, pred = cross_val(X, y, 4, lam, args.folds, rng)
        agree = float((pred == model_pred).mean())
        print(f"  学到的四行 (λ={lam:>7g})：{100*acc:.2f}%   与模型一致率 {100*agree:.1f}%")


if __name__ == "__main__":
    main()
