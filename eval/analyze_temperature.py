"""温度标定的跨数据集分析：T 会不会随测试集变化，能不能迁移。

三件事：
  1. 每个数据集各拟合一个 T，看数值差多少；
  2. 跨集迁移：用 MMAR 拟合的 T 去标定 MMSU，反之亦然；
  3. 温度是"按读法"还是"按数据集"变化的——同时报告单次读出与边缘化。

注意：按 NLL 拟合的 T 不一定是按 ECE 最优的 T，两者都报。

用法：
  python eval/analyze_temperature.py
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))

META = "/ssd/yanjc/Data/audio/mmar/meta/MMAR-meta.json"
AUDIO_ROOT = "/ssd/yanjc/Data/audio/mmar/extract"
MMSU_PROBS = "/tmp/mmsu_base_probs_full.json"


def gold_index(s) -> int | None:
    a = s.answer.strip()
    for i, c in enumerate(s.choices):
        if c.strip() == a:
            return i
    return None


def video_id(sid: str) -> str:
    p = sid.rsplit("_", 2)
    return p[0] if len(p) == 3 else sid


def mmar_splits():
    from mmar_data import load_mmar
    rows = [s for s in load_mmar(META, AUDIO_ROOT) if len(s.choices) == 4]
    rows = [s for s in rows if gold_index(s) is not None]
    groups = sorted({video_id(s.id) for s in rows})
    random.seed(0)
    random.shuffle(groups)
    keep = set(groups[: max(1, int(len(groups) * 0.2))])
    dump = {}
    for f in ("full_0", "full_1", "full_2"):
        for it in json.loads(Path(f"/tmp/bias/{f}.json").read_text()):
            dump[it["id"]] = it
    tr_ids = [s.id for s in rows if video_id(s.id) not in keep]
    te_ids = [s.id for s in rows if video_id(s.id) in keep]
    P_tr = np.array([dump[i]["probs"][0] for i in tr_ids if i in dump])
    Y_tr = np.array([dump[i]["gold_i"] for i in tr_ids if i in dump])
    P_te = np.array([dump[i]["probs"][0] for i in te_ids if i in dump])
    Y_te = np.array([dump[i]["gold_i"] for i in te_ids if i in dump])
    return P_tr, Y_tr, P_te, Y_te


def mmsu_split():
    rows = json.loads(Path(MMSU_PROBS).read_text())
    rows = [r for r in rows if r.get("single_probs")]
    rng = np.random.RandomState(0)
    idx = rng.permutation(len(rows))
    half = len(rows) // 2
    a = [rows[i] for i in idx[:half]]
    b = [rows[i] for i in idx[half:]]
    P_a = np.array([r["single_probs"] for r in a])
    Y_a = np.array([r["gold"] for r in a])
    P_b = np.array([r["single_probs"] for r in b])
    Y_b = np.array([r["gold"] for r in b])
    return P_a, Y_a, P_b, Y_b


def apply_T(P, T):
    Z = np.log(np.clip(P, 1e-12, 1)) / T
    Z = Z - Z.max(1, keepdims=True)
    Q = np.exp(Z)
    return Q / Q.sum(1, keepdims=True)


def ece(P, Y, T=1.0):
    Q = apply_T(P, T)
    conf = Q.max(1)
    corr = (Q.argmax(1) == Y).astype(float)
    b = np.minimum((conf * 10).astype(int), 9)
    e = 0.0
    for k in range(10):
        m = b == k
        if m.any():
            e += m.mean() * abs(conf[m].mean() - corr[m].mean())
    return 100 * e


def fit_T(P, Y):
    grid = np.arange(0.5, 4.01, 0.01)
    logp = np.log(np.clip(P, 1e-12, 1))
    best = (1.0, float("inf"))
    for T in grid:
        Z = logp / T
        Z = Z - Z.max(1, keepdims=True)
        lse = np.log(np.exp(Z).sum(1, keepdims=True))
        nll = -(Z - lse)[np.arange(len(Y)), Y].mean()
        if nll < best[1]:
            best = (float(T), float(nll))
    return best[0]


def main() -> None:
    P_tr, Y_tr, P_te, Y_te = mmar_splits()
    T_mmar = fit_T(P_tr, Y_tr)

    P_a, Y_a, P_b, Y_b = mmsu_split()
    T_mmsu = fit_T(P_a, Y_a)

    print(f"MMAR：训练 {len(Y_tr)} / 留出 {len(Y_te)}   拟合 T={T_mmar:.2f}")
    print(f"MMSU：A 半 {len(Y_a)} / B 半 {len(Y_b)}   拟合 T={T_mmsu:.2f}\n")

    print("| 目标集 | 不标定 | 用本集 T | 用对方集 T |")
    print("|---|---:|---:|---:|")
    print(f"| MMAR 留出 | {ece(P_te, Y_te):.2f}% | {ece(P_te, Y_te, T_mmar):.2f}% | "
          f"{ece(P_te, Y_te, T_mmsu):.2f}% |")
    print(f"| MMSU B 半 | {ece(P_b, Y_b):.2f}% | {ece(P_b, Y_b, T_mmsu):.2f}% | "
          f"{ece(P_b, Y_b, T_mmar):.2f}% |")

    # 每个数据集上"ECE 最优"的 T，与 NLL 最优的 T 对比
    grid = np.arange(0.5, 4.01, 0.05)
    best_ece_m = min(grid, key=lambda t: ece(P_te, Y_te, t))
    best_ece_s = min(grid, key=lambda t: ece(P_b, Y_b, t))
    print(f"\n按 ECE 最优：MMAR T={best_ece_m:.2f}（ECE {ece(P_te,Y_te,best_ece_m):.2f}%）"
          f"   MMSU T={best_ece_s:.2f}（ECE {ece(P_b,Y_b,best_ece_s):.2f}%）")


if __name__ == "__main__":
    main()
