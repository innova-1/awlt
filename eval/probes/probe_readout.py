"""阶段 0 探针：确认首 token 读出这条路在 SALMONN-2 上成立。

只回答三个问题，不做评测：

1. 单次 forward 能否拿到 logits，最后一次前向的最后一个位置是不是答案位；
2. 选项标签（A/B/C/D）是不是单 token，`(A` 这种形态是否也可用；
3. `enable_thinking=True` 能否真的触发推理链。

用法：
  CUDA_VISIBLE_DEVICES=3 python eval/probes/probe_readout.py --model-path /ssd/yanjc/models/SALMONN-2-8B
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))

from adapters import Salmonn2Adapter  # noqa: E402
from mmar_data import load_mmar  # noqa: E402

LETTERS = "ABCDEFGHIJ"
META = "/ssd/yanjc/Data/audio/mmar/meta/MMAR-meta.json"
AUDIO_ROOT = "/ssd/yanjc/Data/audio/mmar/extract"


def build_prompt(sample) -> str:
    opts = "\n".join(
        f"({LETTERS[i]}) {c}" for i, c in enumerate(sample.choices)
    )
    return (
        f"Question: {sample.question}\n"
        f"Options:\n{opts}\n"
        f"The correct answer is ("
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default="/ssd/yanjc/models/SALMONN-2-8B")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n", type=int, default=5)
    args = ap.parse_args()

    import torch

    adapter = Salmonn2Adapter(args.model_path, device=args.device, dtype="bfloat16")
    adapter.load()
    proc, model = adapter.processor, adapter.model
    tok = proc.tokenizer

    # ---------- 问题 2：标签 token ----------
    print("\n=== [2] 标签 token 解析")
    for ch in LETTERS[:6]:
        ids = tok.encode(ch, add_special_tokens=False)
        ids_paren = tok.encode(f"({ch}", add_special_tokens=False)
        print(f"  {ch!r:4s} -> {ids}   '({ch}' -> {ids_paren}"
              f"   [单token: {len(ids) == 1} / {len(ids_paren) == 1}]")

    # ---------- 问题 1：forward 出 logits ----------
    samples = load_mmar(META, AUDIO_ROOT, limit=args.n)
    print(f"\n=== [1] 读出（{len(samples)} 条）")
    label_ids = [tok.encode(ch, add_special_tokens=False)[0] for ch in LETTERS[:4]]

    hits = 0
    for s in samples[: args.n]:
        prompt = build_prompt(s)
        inputs = proc(
            audios=[{"array": adapter._load_wav(s.audio)[0],
                     "sampling_rate": adapter._load_wav(s.audio)[1]}],
            instruction=prompt,
        )
        inputs = {k: v.to(args.device) for k, v in inputs.items() if hasattr(v, "to")}

        with torch.inference_mode():
            out = model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                audio_features=inputs["audio_features"],
                audio_lengths=inputs["audio_lengths"],
                audio_counts=inputs["audio_counts"],
            )

        logits = out.logits
        last = logits[:, -1, :]
        # 只在有效选项上归一化
        n = len(s.choices)
        ids = label_ids[:n]
        sub = last[0, ids].float()
        probs = torch.softmax(sub, dim=-1).tolist()
        pred = LETTERS[int(max(range(n), key=lambda i: probs[i]))]
        gold = LETTERS[s.choices.index(s.answer)] if s.answer in s.choices else "?"
        hits += pred == gold

        print(f"  {s.id[:34]:36s} logits={tuple(logits.shape)} "
              f"P={' '.join(f'{LETTERS[i]}={p:.3f}' for i, p in enumerate(probs))} "
              f"pred={pred} gold={gold} {'OK' if pred == gold else ''}")

        # 看看模型自然想输出什么，验证"最后一个位置=答案位"
        if s is samples[0]:
            top = torch.topk(last[0], 5)
            toks = [tok.decode([i]) for i in top.indices.tolist()]
            print(f"     最后一位 top-5 token: {list(zip(toks, [round(v, 3) for v in top.values.tolist()]))}")
            print(f"     input_ids 长度={inputs['input_ids'].shape[1]} "
                  f"audio_lengths={inputs['audio_lengths'].tolist()} "
                  f"attention_mask.sum={inputs['attention_mask'].sum().item()}")

    print(f"\n  读出命中 {hits}/{min(args.n, len(samples))}（样本太小，仅确认管线通）")

    # ---------- 问题 3：thinking ----------
    print("\n=== [3] thinking 触发")
    s = samples[0]
    prompt = build_prompt(s)
    for enable in (False, True):
        inputs = proc(
            audios=[{"array": adapter._load_wav(s.audio)[0],
                     "sampling_rate": adapter._load_wav(s.audio)[1]}],
            instruction=prompt,
            enable_thinking=enable,
        )
        inputs = {k: v.to(args.device) for k, v in inputs.items() if hasattr(v, "to")}
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=400, do_sample=False)
        text = proc.decode(out[0])
        print(f"\n  enable_thinking={enable}  生成 {out.shape[1]} token")
        print("  " + text[:600].replace("\n", "\n  "))
        print(f"  [含  think 标记: {' think' in text or '思考' in text}]")


if __name__ == "__main__":
    main()
