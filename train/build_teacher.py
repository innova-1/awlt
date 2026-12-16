"""从已落盘的轮转读出概率里构造蒸馏 teacher，并拟合温度 τ。

teacher 定义：同一道题在各轮转下的读出概率，按**内容**累加平均——即位置边缘化分布。
这一步不重新跑模型，直接读 /tmp/bias/full_*.json（probe_bias 的输出，含每轮概率）。

温度标定：p_T 本身过度自信（平均置信 73.8% vs 准确率 65.85%）。先拟合一个标量 τ，
使 softmax(log p_T / τ) 对金标的 NLL 最小，再拿去做学生的目标。这样学生继承的是
**标定后**的置信度，不是 teacher 的过度自信。

用法：
  python train/build_teacher.py --out /ssd/yanjc/results/anchor/teacher.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))

from mmar_data import load_mmar  # noqa: E402

META = "/ssd/yanjc/Data/audio/mmar/meta/MMAR-meta.json"
AUDIO_ROOT = "/ssd/yanjc/Data/audio/mmar/extract"
DUMPS = ["/tmp/bias/full_0.json", "/tmp/bias/full_1.json", "/tmp/bias/full_2.json"]


def gold_index(s) -> int | None:
    a = s.answer.strip()
    for i, c in enumerate(s.choices):
        if c.strip() == a:
            return i
    return None


def video_id(sid: str) -> str:
    parts = sid.rsplit("_", 2)
    return parts[0] if len(parts) == 3 else sid


def content_avg(it) -> list[float]:
    """各轮按内容累加平均 = 对选项位置做边缘化。"""
    k = it["k"]
    tot = [0.0] * k
    for r, p in enumerate(it["probs"]):
        for c in range(k):
            tot[c] += p[(c + r) % k] / k
    return tot


def fit_tau(probs: np.ndarray, gold: np.ndarray, grid: np.ndarray | None = None) -> tuple[float, float]:
    """一维搜索 τ，最小化 -mean log softmax(log p / τ)[gold]。返回 (τ, NLL)。"""
    if grid is None:
        grid = np.arange(0.5, 3.01, 0.01)
    logp = np.log(np.clip(probs, 1e-12, 1.0))
    best = (1.0, float("inf"))
    for t in grid:
        z = logp / t
        z = z - z.max(axis=1, keepdims=True)
        lse = np.log(np.exp(z).sum(axis=1, keepdims=True))
        nll = float(-(z - lse)[np.arange(len(gold)), gold].mean())
        if nll < best[1]:
            best = (float(t), nll)
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/ssd/yanjc/results/anchor/teacher.json")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--test-frac", type=float, default=0.2)
    args = ap.parse_args()

    samples = [s for s in load_mmar(META, AUDIO_ROOT) if len(s.choices) == 4]
    samples = [s for s in samples if gold_index(s) is not None]
    groups = sorted({video_id(s.id) for s in samples})
    rng = random.Random(args.seed)
    rng.shuffle(groups)
    n_test = max(1, int(len(groups) * args.test_frac))
    test_groups = set(groups[:n_test])
    train_ids = {s.id for s in samples if video_id(s.id) not in test_groups}

    dump = {}
    for f in DUMPS:
        for it in json.loads(Path(f).read_text()):
            dump[it["id"]] = it

    rows, missing = [], 0
    for s in samples:
        if s.id not in train_ids:
            continue
        it = dump.get(s.id)
        if it is None or it["k"] != 4:
            missing += 1
            continue
        rows.append({"id": s.id, "p": content_avg(it), "gold": gold_index(s)})

    probs = np.array([r["p"] for r in rows], dtype=np.float64)
    gold = np.array([r["gold"] for r in rows])
    tau, nll = fit_tau(probs, gold)

    acc = float((probs.argmax(axis=1) == gold).mean())
    mean_conf = float(probs.max(axis=1).mean())
    print(f"训练集 teacher：{len(rows)} 道（缺 {missing} 道）")
    print(f"  准确率 {100*acc:.2f}%  平均置信 {100*mean_conf:.1f}%  NLL {nll:.4f}")
    print(f"  拟合温度 τ={tau:.2f}  → 标定后 NLL {nll:.4f}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"tau": tau, "rows": rows}, ensure_ascii=False),
                              encoding="utf-8")
    print(f"[done] -> {args.out}")


if __name__ == "__main__":
    main()
