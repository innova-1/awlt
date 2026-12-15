"""阶段 0 探针之二：定读出形态 + 验证能否产生推理链。

两个问题：
  1. 读出应该读 "A".."D" 还是 "(A".."(D"？在 N 条样本上比准确率。
  2. 模型能不能被要求"先推理再回答"？这是 RRSD 能否成立的唯一前提。

用法：
  CUDA_VISIBLE_DEVICES=3 python eval/probes/probe_reading.py --limit 100
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))

from adapters import Salmonn2Adapter  # noqa: E402
from mmar_data import load_mmar  # noqa: E402

LETTERS = "ABCDEFGHIJ"
META = "/ssd/yanjc/Data/audio/mmar/meta/MMAR-meta.json"
AUDIO_ROOT = "/ssd/yanjc/Data/audio/mmar/extract"


def build_prompt(sample, tail: str) -> str:
    opts = "\n".join(f"({LETTERS[i]}) {c}" for i, c in enumerate(sample.choices))
    return f"Question: {sample.question}\nOptions:\n{opts}\n{tail}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default="/ssd/yanjc/models/SALMONN-2-8B")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=100)
    args = ap.parse_args()

    import torch

    adapter = Salmonn2Adapter(args.model_path, device=args.device, dtype="bfloat16")
    adapter.load()
    proc, model = adapter.processor, adapter.model
    tok = proc.tokenizer

    samples = load_mmar(META, AUDIO_ROOT, limit=args.limit)
    print(f"\n=== 读出形态对比（{len(samples)} 条）")

    # 两种标签形态 + 两种题面收尾
    bare_ids = [tok.encode(c, add_special_tokens=False)[0] for c in LETTERS]
    paren_ids = [tok.encode(f"({c}", add_special_tokens=False)[0] for c in LETTERS]

    variants = [
        ("尾部'The correct answer is (' + 裸字母", "The correct answer is (", bare_ids),
        ("尾部'The correct answer is '  + '(X'", "The correct answer is ", paren_ids),
        ("尾部'Answer: '               + 裸字母", "Answer: ", bare_ids),
        ("尾部'Answer: '               + '(X'", "Answer: ", paren_ids),
    ]

    for name, tail, ids in variants:
        hit = tot = 0
        for s in samples:
            wav, sr = adapter._load_wav(s.audio)
            inputs = proc(audios=[{"array": wav, "sampling_rate": sr}],
                          instruction=build_prompt(s, tail))
            inputs = {k: v.to(args.device) for k, v in inputs.items() if hasattr(v, "to")}
            with torch.inference_mode():
                out = model(input_ids=inputs["input_ids"],
                            attention_mask=inputs["attention_mask"],
                            audio_features=inputs["audio_features"],
                            audio_lengths=inputs["audio_lengths"],
                            audio_counts=inputs["audio_counts"])
            n = len(s.choices)
            sub = out.logits[0, -1, ids[:n]].float()
            pred = int(torch.argmax(sub))
            gold = s.choices.index(s.answer) if s.answer in s.choices else -1
            hit += pred == gold
            tot += 1
        print(f"  {name:40s} acc={100*hit/tot:6.2f}%  ({hit}/{tot})")

    # ---------- 能否触发推理链 ----------
    print("\n=== 推理链触发（3 条样本 × 3 种题面）")
    probes = [
        ("原始（无推理要求）", "The correct answer is (", False),
        ("显式要求推理", "First think step by step about the audio, then give the answer.\nThe correct answer is (", False),
        ("thinking=True + 显式要求", "First think step by step about the audio, then give the answer.\nThe correct answer is (", True),
    ]
    for name, tail, enable in probes:
        s = samples[0]
        wav, sr = adapter._load_wav(s.audio)
        inputs = proc(audios=[{"array": wav, "sampling_rate": sr}],
                      instruction=build_prompt(s, tail), enable_thinking=enable)
        inputs = {k: v.to(args.device) for k, v in inputs.items() if hasattr(v, "to")}
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=500, do_sample=False)
        text = proc.decode(out[0])
        has_think = ("think" in text) or ("<|begin_of_thought|>" in text)
        print(f"\n  [{name}] enable_thinking={enable}  {out.shape[1]} token, "
              f"含 think 标记={has_think}")
        print("    " + text[:500].replace("\n", "\n    "))


if __name__ == "__main__":
    main()
