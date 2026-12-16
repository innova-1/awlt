"""在 anchor 训练的**同一批留出题**上，算单次读出与位置边缘化的基线。

为什么需要这一步：位置边缘化的 65.49% 是在全量 994 题上算的，其中包含 anchor
训练用的题；直接和锚点在留出集上的准确率比是不公平的。这里复现训练脚本的切分
（同 seed、同视频分组），只在留出题上重算两个基线。

用法：
  python eval/probes/compare_heldout.py
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))

from mmar_data import load_mmar  # noqa: E402

META = "/ssd/yanjc/Data/audio/mmar/meta/MMAR-meta.json"
AUDIO_ROOT = "/ssd/yanjc/Data/audio/mmar/extract"
DUMPS = ["/tmp/bias/full_0.json", "/tmp/bias/full_1.json", "/tmp/bias/full_2.json"]


def video_id(sid: str) -> str:
    parts = sid.rsplit("_", 2)
    return parts[0] if len(parts) == 3 else sid


def gold_index(s) -> int | None:
    a = s.answer.strip()
    for i, c in enumerate(s.choices):
        if c.strip() == a:
            return i
    return None


def heldout_ids(seed: int = 0, test_frac: float = 0.2) -> set[str]:
    """复现训练脚本的切分。

    注意必须**同样剔除金标对不上的题**再分组：训练脚本剔了 3 条，分组数因此从 757
    变成 755；若这里不过滤，随机洗牌后留出的就是另一批题，两边数字不可比。
    """
    samples = [s for s in load_mmar(META, AUDIO_ROOT) if len(s.choices) == 4]
    samples = [s for s in samples if gold_index(s) is not None]
    groups = sorted({video_id(s.id) for s in samples})
    random.seed(seed)
    random.shuffle(groups)
    n_test = max(1, int(len(groups) * test_frac))
    test_groups = set(groups[:n_test])
    return {s.id for s in samples if video_id(s.id) in test_groups}


def content_avg(it):
    k = it["k"]
    tot = [0.0] * k
    for r, p in enumerate(it["probs"]):
        for c in range(k):
            tot[c] += p[(c + r) % k] / k
    return tot


def main() -> None:
    ids = heldout_ids()
    items = {}
    for f in DUMPS:
        for it in json.loads(Path(f).read_text()):
            items[it["id"]] = it

    got = [items[i] for i in ids if i in items]
    missing = len(ids) - len(got)
    print(f"留出题 {len(ids)} 道，其中有读出概率的 {len(got)} 道（缺 {missing} 道）\n")

    single = sum(1 for it in got if int(np.argmax(it["probs"][0])) == it["gold_i"])
    marg = sum(1 for it in got
               if int(np.argmax(content_avg(it))) == it["gold_i"])
    n = len(got)
    print(f"单次读出（rot=0）  {single}/{n} = {100*single/n:.2f}%")
    print(f"位置边缘化         {marg}/{n} = {100*marg/n:.2f}%")


if __name__ == "__main__":
    main()
