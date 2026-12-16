"""探针：不用选项编号，直接给每个选项文本打似然分。

动机：读出（readout）把决策压缩到 A/B/C/D 四个标签 token 上，而标签 token
在输出层各有先验，位置偏置因此无法靠换字母表消除（见 probe_bias.py）。
这条路线**完全绕开标签 token**——同一段音频、同一个题面，把每个选项的文本
分别接在 assistant 轮开头，算它的对数似然，然后四选一。

两种聚合方式：
  sum  ：原始对数似然，长选项天然吃亏（每个 token 都是负贡献）
  mean ：按 token 数归一，即"困惑度"口径，消除长度效应

两种题面：
  --with-options  。选项列表放进题面（模型能看到别的选项，但位置可能又开始起作用）
  默认            。题面只有问题，四个选项各自独立打分（结构上无位置可言）

用法：
  CUDA_VISIBLE_DEVICES=3 python eval/probes/probe_ppl.py --limit 200 \
    --dump /tmp/bias/ppl.json
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))

from adapters import Salmonn2Adapter  # noqa: E402
from mmar_data import load_mmar  # noqa: E402

META = "/ssd/yanjc/Data/audio/mmar/meta/MMAR-meta.json"
AUDIO_ROOT = "/ssd/yanjc/Data/audio/mmar/extract"


def build_instruction(question: str, choices: list[str], with_options: bool) -> str:
    if not with_options:
        return f"{question.strip()}\n\nAnswer:"
    from readout import get_alphabet
    letters = get_alphabet("abcd")
    opts = "\n".join(f"({letters[i]}) {c}" for i, c in enumerate(choices))
    return f"{question.strip()}\n{opts}\n\nAnswer:"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default="/ssd/yanjc/models/SALMONN-2-8B")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--with-options", action="store_true",
                    help="选项列表放进题面；默认只给问题，各选项独立打分")
    ap.add_argument("--dump", default=None)
    args = ap.parse_args()

    adapter = Salmonn2Adapter(args.model_path, device=args.device, dtype="bfloat16")
    adapter.load()

    samples = load_mmar(META, AUDIO_ROOT, limit=args.limit)

    rows = []
    for i, s in enumerate(samples, 1):
        if not 2 <= len(s.choices) <= 6:
            continue
        try:
            gold_i = s.choices.index(s.answer)
        except ValueError:
            continue
        instruction = build_instruction(s.question, s.choices, args.with_options)

        logs, lens = [], []
        for c in s.choices:
            lp, n = adapter.score_continuation(s.audio, instruction, " " + c)
            logs.append(lp)
            lens.append(n)

        pred_sum = max(range(len(logs)), key=lambda j: logs[j])
        mean_lp = [logs[j] / max(1, lens[j]) for j in range(len(logs))]
        pred_mean = max(range(len(mean_lp)), key=lambda j: mean_lp[j])

        rows.append({
            "id": s.id, "k": len(s.choices), "gold_i": gold_i,
            "logprob": logs, "n_tokens": lens,
            "pred_sum": pred_sum, "pred_mean": pred_mean,
            "len_chars": [len(c) for c in s.choices],
        })
        if i % 25 == 0:
            print(f"  {i}/{len(samples)} ...", flush=True)

    n = len(rows)
    acc_sum = sum(1 for r in rows if r["pred_sum"] == r["gold_i"]) / n
    acc_mean = sum(1 for r in rows if r["pred_mean"] == r["gold_i"]) / n

    print(f"\n=== 准确率（n={n}，{'+选项列表' if args.with_options else '仅问题'}）")
    print(f"  sum  （原始对数似然）: {100*acc_sum:.2f}%")
    print(f"  mean （按 token 归一）: {100*acc_mean:.2f}%")

    # 首选项超额：无编号时也能看出模型是否偏向第一个列出的选项
    first = sum(1 for r in rows if r["pred_mean"] == 0) / n
    uniform_first = sum(1.0 / r["k"] for r in rows) / n
    print(f"\n=== 选中第一个选项的比例（mean 口径）：{100*first:.1f}%"
          f"  （均匀基线 {100*uniform_first:.1f}%）")

    # 长度效应：错题是否更可能是长选项
    gold_len = statistics.fmean([r["len_chars"][r["gold_i"]] for r in rows])
    pred_len = statistics.fmean([r["len_chars"][r["pred_mean"]] for r in rows])
    print(f"=== 平均字符数：金标 {gold_len:.1f}，预测 {pred_len:.1f}")

    if args.dump:
        Path(args.dump).write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
        print(f"\n[dump] {n} 题 -> {args.dump}")


if __name__ == "__main__":
    main()
