"""阶段 0 探针之三：模型没有原生 thinking，能否用"提示词强制的描述"代替教师链。

背景：SALMONN-2 在任何设置下都是"先给答案、再解释"，`enable_thinking` 不产生
思考块。但论文的教师链本质是"在答案前缀之前多一段内容，然后在链末读出"。
所以关键问题变成：**这段内容会不会改变模型的决策？**

做法：对每条样本
  A. 直接读出：题面以 "The correct answer is (" 收尾，取末位 logits；
  B. 链末读出：先让它生成一段"描述音频证据"的文字，把这段文字接回答案前缀之后再读出。
比较 A/B 的准确率，并统计"修复/破坏"了多少题——这正是论文在 JEval 上做的诊断。

用法：
  CUDA_VISIBLE_DEVICES=3 python eval/probes/probe_chain.py --limit 50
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

EXPLAIN = (
    "First describe the acoustic evidence relevant to this question in detail. "
    "Do not answer yet."
)


def head(sample) -> str:
    opts = "\n".join(f"({LETTERS[i]}) {c}" for i, c in enumerate(sample.choices))
    return f"Question: {sample.question}\nOptions:\n{opts}\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default="/ssd/yanjc/models/SALMONN-2-8B")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--explain-tokens", type=int, default=200)
    args = ap.parse_args()

    import torch

    adapter = Salmonn2Adapter(args.model_path, device=args.device, dtype="bfloat16")
    adapter.load()
    proc, model = adapter.processor, adapter.model
    tok = proc.tokenizer
    lab = [tok.encode(c, add_special_tokens=False)[0] for c in LETTERS]

    samples = load_mmar(META, AUDIO_ROOT, limit=args.limit)

    def readout(inputs):
        inputs = {k: v.to(args.device) for k, v in inputs.items() if hasattr(v, "to")}
        with torch.inference_mode():
            out = model(input_ids=inputs["input_ids"],
                        attention_mask=inputs["attention_mask"],
                        audio_features=inputs["audio_features"],
                        audio_lengths=inputs["audio_lengths"],
                        audio_counts=inputs["audio_counts"])
        return out.logits[0, -1, :]

    def probs(logit_row, n):
        sub = logit_row[lab[:n]].float()
        return torch.softmax(sub, dim=-1).tolist()

    res = []
    for i, s in enumerate(samples, 1):
        wav, sr = adapter._load_wav(s.audio)
        audio = [{"array": wav, "sampling_rate": sr}]
        gold = s.choices.index(s.answer) if s.answer in s.choices else -1

        # A：直接读出
        inp_a = proc(audios=audio, instruction=head(s) + "The correct answer is (")
        pA = probs(readout(inp_a), len(s.choices))

        # 生成描述
        inp_e = proc(audios=audio, instruction=head(s) + EXPLAIN)
        inp_e = {k: v.to(args.device) for k, v in inp_e.items() if hasattr(v, "to")}
        with torch.inference_mode():
            gen = model.generate(**inp_e, max_new_tokens=args.explain_tokens,
                                 do_sample=False)
        explanation = proc.decode(gen[0])

        # B：链末读出
        instr_b = head(s) + EXPLAIN + "\n" + explanation.strip() + \
                  "\nThe correct answer is ("
        inp_b = proc(audios=audio, instruction=instr_b)
        pB = probs(readout(inp_b), len(s.choices))

        predA = max(range(len(pA)), key=lambda k: pA[k])
        predB = max(range(len(pB)), key=lambda k: pB[k])
        res.append({"id": s.id, "gold": gold, "A": predA, "B": predB,
                    "pA": pA, "pB": pB, "explen": len(explanation.split())})
        if i % 10 == 0:
            print(f"  {i}/{len(samples)} ...", flush=True)

    n = len(res)
    accA = sum(r["A"] == r["gold"] for r in res) / n
    accB = sum(r["B"] == r["gold"] for r in res) / n
    fixed = sum(r["A"] != r["gold"] and r["B"] == r["gold"] for r in res)
    broke = sum(r["A"] == r["gold"] and r["B"] != r["gold"] for r in res)
    changed = sum(r["A"] != r["B"] for r in res)
    print(f"\n=== 结果（{n} 条）")
    print(f"  直接读出 A     : {100*accA:.2f}%")
    print(f"  链末读出 B     : {100*accB:.2f}%")
    print(f"  决策被改变     : {changed}/{n}")
    print(f"  修复 / 破坏    : {fixed} / {broke}")
    print(f"  描述平均词数   : {sum(r['explen'] for r in res)/n:.0f}")


if __name__ == "__main__":
    main()
