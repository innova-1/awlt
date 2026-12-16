"""汇总多套标签字母表的位置偏置，并用自助法给出置信区间。

输入是 probe_bias.py --dump 落盘的逐题结果（列表，元素含 k / picked_pos / picked）。
判据有三条，都不依赖选项数：

1. **槽位超额**：每题选中槽 j 的频率减去 1/k，再跨题平均。0 = 无位置偏好。
   这是主判据，因为它对"有多少道 2 选项题、多少道 6 选项题"不敏感。
2. **内容一致性**：轮转选项后仍选中同一内容的比例，等价于"1 - 位置依赖"。
3. **旋转准确率均值**：去偏后的准确率估计。

n=199 时单个题目的噪声不小，因此每条数都给 95% 自助法区间；区间跨 0 的
超额视为不可区分于无偏置。

用法：
  python eval/probes/analyze_bias.py \
    --run ABCD:/tmp/bias/abcd.json --run XYZW:/tmp/bias/xyz.json \
    --run 数字:/tmp/bias/digit.json --run 小写:/tmp/bias/lower.json \
    --run 静音:/tmp/bias/silence.json
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def slot_excess(items: list[dict], n_slots: int) -> list[float]:
    out = []
    for j in range(n_slots):
        vals = [(it["picked_pos"].count(j) - 1) / it["k"]
                for it in items if it["k"] > j]
        out.append(sum(vals) / len(vals) if vals else 0.0)
    return out


def consistency(items: list[dict]) -> float:
    return sum(1 for it in items if len(set(it["picked"])) == 1) / len(items)


def raw_acc(items: list[dict]) -> float:
    """rot=0（即不轮转）下的准确率。"""
    return sum(1 for it in items if it["picked"][0] == it["gold_i"]) / len(items)


def debias_acc(items: list[dict]) -> float:
    """各题 k 次轮转的准确率均值再跨题平均。

    picked[r] 就是第 r 次轮转选中的**内容**下标（probe_bias.py 已换算过），
    因此与 gold_i 比较即可，不需要知道 gold 落在哪个槽。
    """
    return sum(sum(1 for c in it["picked"] if c == it["gold_i"]) / it["k"]
               for it in items) / len(items)


def boot(items: list[dict], fn, n_boot: int, rng: random.Random):
    stats = [fn([rng.choice(items) for _ in items]) for _ in range(n_boot)]
    stats.sort()
    lo = stats[int(0.025 * n_boot)]
    hi = stats[int(0.975 * n_boot) - 1]
    return lo, hi


def load(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="标签:json 路径")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    rows = []
    for spec in args.run:
        label, _, path = spec.partition(":")
        items = load(Path(path))
        n_slots = max(it["k"] for it in items)
        ex = slot_excess(items, n_slots)
        ex_ci = [boot(items, lambda xs, j=j: slot_excess(xs, n_slots)[j], args.boot, rng)
                 for j in range(n_slots)]
        c = consistency(items)
        c_ci = boot(items, consistency, args.boot, rng)
        rows.append((label, len(items), n_slots, ex, ex_ci, c, c_ci))

    print("| 字母表 | n | " + " | ".join(f"槽{i+1}" for i in range(4)) +
          " | 内容一致性 |")
    print("|---|---:|" + "---:|" * 4 + "---:|")
    for label, n, n_slots, ex, ex_ci, c, c_ci in rows:
        cells = []
        for j in range(4):
            if j < n_slots:
                cells.append(f"{100*ex[j]:+.1f}")
            else:
                cells.append("—")
        print(f"| {label} | {n} | " + " | ".join(cells) + f" | {100*c:.1f}% |")

    print("\n准确率")
    for spec in args.run:
        label, _, path = spec.partition(":")
        items = load(Path(path))
        print(f"  {label:8s} 不轮转 {100*raw_acc(items):.2f}%   "
              f"去偏 {100*debias_acc(items):.2f}%")

    print("\n95% 自助法区间（槽位超额 / 内容一致性）")
    for label, n, n_slots, ex, ex_ci, c, c_ci in rows:
        parts = [f"槽{j+1} [{100*lo:+.1f},{100*hi:+.1f}]"
                 for j, (lo, hi) in enumerate(ex_ci) if j < min(4, n_slots)]
        print(f"  {label:8s} " + "  ".join(parts) +
              f"  一致性 [{100*c_ci[0]:.1f}%,{100*c_ci[1]:.1f}%]")


if __name__ == "__main__":
    main()
