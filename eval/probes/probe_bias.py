"""探针：读出是否存在选项位置偏置。

判据的黄金标准是**置换**：同一段音频、同一道题，只把选项在位置上轮转。
· 若模型没有位置偏置，它选中的是**内容**，轮转后仍指向同一个选项；
· 若模型有位置偏置，它选中的是**位置**，轮转会把它带到不同内容上。

输出三组数：
  1. 每种轮转下预测落在哪个位置（位置分布，反映纯偏置）；
  2. 轮转后仍选中同一内容的比例（内容一致性）；
  3. 各轮转下的准确率及其均值（均值即去偏后的估计）。

用法：
  CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1 python eval/probes/probe_bias.py --limit 200
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))

from adapters import Salmonn2Adapter  # noqa: E402
from mmar_data import load_mmar  # noqa: E402
from readout import LETTERS, build_readout_prompt, resolve_label_ids  # noqa: E402

META = "/ssd/yanjc/Data/audio/mmar/meta/MMAR-meta.json"
AUDIO_ROOT = "/ssd/yanjc/Data/audio/mmar/extract"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default="/ssd/yanjc/models/SALMONN-2-8B")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=200)
    args = ap.parse_args()

    adapter = Salmonn2Adapter(args.model_path, device=args.device, dtype="bfloat16")
    adapter.load()
    label_ids = resolve_label_ids(adapter.processor.tokenizer, 6)

    samples = load_mmar(META, AUDIO_ROOT, limit=args.limit)

    # 选项数在 2–6 之间变化，位置统计与轮转次数都必须按每题实际选项数来
    pos_dist = {LETTERS[i]: 0 for i in range(6)}
    raw_correct = 0          # 不轮转（rot=0）的准确率
    debias_sum = 0.0         # 每题轮转平均准确率之和 -> 去偏估计
    consistent = 0
    n_items = 0
    always_a = 0             # 所有轮转都选 A 位的题数
    a_any = 0                # 至少一次选 A 位的题数

    for i, s in enumerate(samples, 1):
        k = len(s.choices)
        if k < 2 or k > 6:
            continue
        try:
            gold_i = s.choices.index(s.answer)
        except ValueError:
            continue

        picked = []
        picked_pos = []
        correct_rots = 0
        for rot in range(k):
            # 循环右移 rot 位：内容顺序旋转，位置随之变化
            order = [(j - rot) % k for j in range(k)]
            rotated = [s.choices[o] for o in order]
            prompt = build_readout_prompt(s.question, rotated)
            probs = adapter.forward_logits(s.audio, prompt, label_ids[:k])
            p = max(range(k), key=lambda t: probs[t])
            # 位置 p 上放的是原内容 order[p]
            picked.append(order[p])
            picked_pos.append(p)
            pos_dist[LETTERS[p]] += 1
            if order[p] == gold_i:
                correct_rots += 1

        if picked[0] == gold_i:
            raw_correct += 1
        if all(pp == 0 for pp in picked_pos):
            always_a += 1
        if 0 in picked_pos:
            a_any += 1
        # 内容一致性：k 次轮转里选中的原内容是否都一样
        if len(set(picked)) == 1:
            consistent += 1
        debias_sum += correct_rots / k
        n_items += 1

        if i % 50 == 0:
            print(f"  {i}/{len(samples)} ...", flush=True)

    total_draws = sum(pos_dist.values())
    print(f"\n=== 位置分布（轮转后累计，共 {total_draws} 次）")
    for letter, v in pos_dist.items():
        if v:
            print(f"  {letter}: {v} ({100*v/total_draws:.1f}%)")

    print(f"\n=== 准确率（n={n_items}）")
    print(f"  不轮转（rot=0） : {raw_correct}/{n_items} = {100*raw_correct/n_items:.2f}%")
    print(f"  去偏（各题轮转平均）: {100*debias_sum/n_items:.2f}%")

    print(f"\n=== 内容一致性：{consistent}/{n_items} = {100*consistent/n_items:.1f}%"
          f"  （越高说明越按内容决策）")


if __name__ == "__main__":
    main()
