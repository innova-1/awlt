"""探针：把读出提示词换成与生成式**完全一致**，在读字母前一个 token 的位置做读出。

要验证的强预测是：贪心解码的第一个 token 就是该位置 logits 的 argmax。
因此只要模型确实以字母开头，读出结果应当与生成式逐条相同：

  · 若首个生成 token 是裸字母 `D`        -> 用 {A,B,C,D} 读出应完全一致；
  · 若首个生成 token 是 `(D`（单 token） -> 用 {(A,(B,(C,(D} 读出应完全一致；
  · 若首个 token 是别的（"The"/"(" 等）  -> 两种读法都可能不一致，需要单独统计。

输出四组数：首个 token 的形态分布、两种读法与生成式的一致率、三者各自的准确率。

用法：
  CUDA_VISIBLE_DEVICES=4 python eval/probes/probe_align.py --limit 200
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))

from adapters import Salmonn2Adapter  # noqa: E402
from mmar_data import load_mmar  # noqa: E402
from prompts import build_prompt  # noqa: E402
from readout import LETTERS, resolve_label_ids  # noqa: E402

META = "/ssd/yanjc/Data/audio/mmar/meta/MMAR-meta.json"
AUDIO_ROOT = "/ssd/yanjc/Data/audio/mmar/extract"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default="/ssd/yanjc/models/SALMONN-2-8B")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--preset", default="letter_text")
    args = ap.parse_args()

    import torch

    adapter = Salmonn2Adapter(args.model_path, device=args.device, dtype="bfloat16")
    adapter.load()
    tok = adapter.processor.tokenizer
    bare_ids = resolve_label_ids(tok, 6, paren=False)
    paren_ids = resolve_label_ids(tok, 6, paren=True)

    samples = load_mmar(META, AUDIO_ROOT, limit=args.limit)

    shape = {"裸字母": 0, "带括号": 0, "其它": 0}
    agree_bare = agree_paren = agree_any = 0
    acc_bare = acc_paren = acc_gen = 0
    n = 0

    for i, s in enumerate(samples, 1):
        k = len(s.choices)
        if s.answer not in s.choices:
            continue
        gold = s.choices.index(s.answer)

        instr = build_prompt(s.question, s.choices, args.preset)
        inputs = adapter.build_inputs(s.audio, instr)
        inputs = {kk: v.to(args.device) for kk, v in inputs.items() if hasattr(v, "to")}

        with torch.inference_mode():
            out = adapter.model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                audio_features=inputs["audio_features"],
                audio_lengths=inputs["audio_lengths"],
                audio_counts=inputs["audio_counts"],
            )
            row = out.logits[0, -1, :]
            gen = adapter.model.generate(**inputs, max_new_tokens=8, do_sample=False)

        p_bare = torch.softmax(row[bare_ids[:k]].float(), -1)
        p_paren = torch.softmax(row[paren_ids[:k]].float(), -1)
        pick_bare = int(torch.argmax(p_bare))
        pick_paren = int(torch.argmax(p_paren))

        # 生成端：第一个非特殊 token 是什么形态、指代哪个选项。
        # 注意：SALMONN 的 generate 走 inputs_embeds，返回的**已经只有新 token**，
        # 不能再按 prompt 长度切片（切了会得到空列表）。
        gen_ids = gen[0].tolist()
        first_txt = tok.decode(gen_ids[:1], skip_special_tokens=False).strip()
        text = adapter.decode(gen[0])

        letter_gen = None
        if first_txt.upper() in list(LETTERS[:k]):
            shape["裸字母"] += 1
            letter_gen = LETTERS.index(first_txt.upper())
        elif len(first_txt) >= 2 and first_txt[0] == "(" and first_txt[1].upper() in list(LETTERS[:k]):
            shape["带括号"] += 1
            letter_gen = LETTERS.index(first_txt[1].upper())
        else:
            shape["其它"] += 1
            # 退一步：从完整输出里找第一个出现的选项字母
            for ch in text:
                if ch.upper() in list(LETTERS[:k]):
                    letter_gen = LETTERS.index(ch.upper())
                    break

        n += 1
        agree_bare += pick_bare == letter_gen
        agree_paren += pick_paren == letter_gen
        agree_any += (pick_bare == letter_gen) or (pick_paren == letter_gen)
        acc_bare += pick_bare == gold
        acc_paren += pick_paren == gold
        acc_gen += letter_gen == gold

        if i % 50 == 0:
            print(f"  {i}/{len(samples)} ...", flush=True)

    print(f"\n=== 首个生成 token 的形态（n={n}）")
    for kk, v in shape.items():
        print(f"  {kk}: {v} ({100*v/n:.1f}%)")

    print(f"\n=== 与生成式的一致率")
    print(f"  裸字母读出 : {agree_bare}/{n} = {100*agree_bare/n:.1f}%")
    print(f"  带括号读出 : {agree_paren}/{n} = {100*agree_paren/n:.1f}%")
    print(f"  任一命中   : {agree_any}/{n} = {100*agree_any/n:.1f}%")

    print(f"\n=== 准确率")
    print(f"  裸字母读出 : {acc_bare}/{n} = {100*acc_bare/n:.2f}%")
    print(f"  带括号读出 : {acc_paren}/{n} = {100*acc_paren/n:.2f}%")
    print(f"  生成式     : {acc_gen}/{n} = {100*acc_gen/n:.2f}%")


if __name__ == "__main__":
    main()
