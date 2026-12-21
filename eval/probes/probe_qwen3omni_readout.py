"""在 Qwen3-Omni-Thinking 上复现 *General Decision Models*（arXiv 2610.03935）§6 的
First-Token Decision Readout 与 thinking 链末读出。

读出方式：把 next-token 分布用 vLLM structured_outputs.choice 限制在 A/B/C/D 上，
取归一化概率（logprobs）作为决策分布，argmax 为预测。

模式：
  direct_plain : 无 chat template，音频占位 + 题面 + "The correct answer is ("
  direct_chat  : chat template，assistant 轮以 "The correct answer is (" 开头（不思考）
  chain_end    : chat template，assistant 轮 = 已有 thinking 链 + 答案前缀

用法：
  CUDA_VISIBLE_DEVICES=1,2 python eval/probes/probe_qwen3omni_readout.py \
      --out /ssd/yanjc/results/mmar/qwen3omni-readout-probe --limit 50
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))

from mmar_data import load_mmar  # noqa: E402
from gen_mmar_qwen3omni import atomic_write_json, load_wav_16k  # noqa: E402

DEFAULT_META = "/ssd/yanjc/Data/audio/mmar/meta/MMAR-meta.json"
DEFAULT_AUDIO_ROOT = "/ssd/yanjc/Data/audio/mmar/extract"
LETTERS = "ABCD"
AUDIO_PLACEHOLDER = "<|audio_start|><|audio_pad|><|audio_end|>"


def paper_body(question: str, choices: list[str]) -> str:
    opts = "\n".join(f"({LETTERS[i]}) {c}" for i, c in enumerate(choices))
    return f"{question}\n{opts}\nThe correct answer is ("


LETTERTEXT_INSTR = "Answer with the option's letter and its full text."


def build_prompt(mode: str, question: str, choices: list[str], reasoning: str | None) -> str:
    body = paper_body(question, choices)
    opts = "\n".join(f"({LETTERS[i]}) {c}" for i, c in enumerate(choices))
    if mode == "direct_plain":
        return AUDIO_PLACEHOLDER + body
    if mode == "direct_chat":
        return (f"<|im_start|>user\n{AUDIO_PLACEHOLDER}{question}\n"
                f"{opts}<|im_end|>\n"
                f"<|im_start|>assistant\nThe correct answer is (")
    if mode == "direct_letter":
        return (f"<|im_start|>user\n{AUDIO_PLACEHOLDER}{question}\n{opts}\n\n"
                f"{LETTERTEXT_INSTR}<|im_end|>\n"
                f"<|im_start|>assistant\nThe correct answer is (")
    if mode == "chain_plain":
        r = (reasoning or "")
        r = r.replace("<think>", "").replace("</think>", "").strip()
        return (f"<|im_start|>user\n{AUDIO_PLACEHOLDER}{question}\n{opts}<|im_end|>\n"
                f"<|im_start|>assistant\n{r}\nThe correct answer is (")
    if mode == "chain_natural":
        return (f"<|im_start|>user\n{AUDIO_PLACEHOLDER}{question}\n{opts}<|im_end|>\n"
                f"<|im_start|>assistant\n{reasoning or ''}\n\n(")
    if mode == "chain_letter":
        return (f"<|im_start|>user\n{AUDIO_PLACEHOLDER}{question}\n{opts}\n\n"
                f"{LETTERTEXT_INSTR}<|im_end|>\n"
                f"<|im_start|>assistant\n{reasoning or ''}\nThe correct answer is (")
    # chain_end: user question+options (no instruction), assistant = reasoning incl. think tags
    return (f"<|im_start|>user\n{AUDIO_PLACEHOLDER}{question}\n{opts}<|im_end|>\n"
            f"<|im_start|>assistant\n{reasoning or ''}\nThe correct answer is (")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", default="/ssd/common/LLMs/Qwen3-Omni-30B-A3B-Thinking")
    p.add_argument("--meta", default=DEFAULT_META)
    p.add_argument("--audio-root", default=DEFAULT_AUDIO_ROOT)
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--ids", nargs="*", default=None)
    p.add_argument("--modes", nargs="+", default=["direct_plain", "direct_chat", "chain_end"],
                   choices=["direct_plain", "direct_chat", "direct_letter", "chain_end", "chain_plain", "chain_letter", "chain_natural"])
    p.add_argument("--pred-dir", default="/ssd/yanjc/results/mmar/qwen3omni-thinking")
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--tp", type=int, default=2)
    p.add_argument("--gpu-mem-util", type=float, default=0.52)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-num-seqs", type=int, default=32)
    return p.parse_args()


def load_chains(pred_dir: str) -> dict[str, str]:
    detail = Path(pred_dir) / "detail.jsonl"
    out = {}
    for line in detail.open(encoding="utf-8"):
        rec = json.loads(line)
        raw = rec.get("prediction_raw") or ""
        reasoning = raw.split("</think>")[0] + "</think>" if "</think>" in raw else raw
        out[rec["id"]] = reasoning.strip()
    return out


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    samples = load_mmar(args.meta, args.audio_root, limit=args.limit, ids=args.ids)
    samples = [s for s in samples if len(s.choices) == 4]
    print(f"[data] {len(samples)} 题, modes={args.modes}", flush=True)
    chains = load_chains(args.pred_dir) if any(m.startswith("chain_") for m in args.modes) else {}

    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams
    t0 = time.time()
    llm = LLM(
        model=args.model_path, tensor_parallel_size=args.tp, dtype="bfloat16",
        max_model_len=args.max_model_len, gpu_memory_utilization=args.gpu_mem_util,
        limit_mm_per_prompt={"audio": 1}, max_num_seqs=args.max_num_seqs,
        disable_custom_all_reduce=True,
    )
    print(f"[model] loaded in {time.time()-t0:.1f}s", flush=True)

    sampling = SamplingParams(
        max_tokens=1, temperature=1.0, logprobs=4,
        structured_outputs=StructuredOutputsParams(choice=list(LETTERS)),
    )

    for mode in args.modes:
        t_start = time.time()
        todo = samples if not mode.startswith("chain_") else [s for s in samples if chains.get(s.id)]
        rows = []
        for b0 in range(0, len(todo), args.batch_size):
            batch = todo[b0:b0 + args.batch_size]
            reqs = [{
                "prompt": build_prompt(mode, s.question, s.choices, chains.get(s.id)),
                "multi_modal_data": {"audio": load_wav_16k(s.audio)},
            } for s in batch]
            outs = llm.generate(reqs, sampling)
            for s, o in zip(batch, outs):
                probs = {L: 0.0 for L in LETTERS}
                top = []
                lp = o.outputs[0].logprobs[0] if o.outputs and o.outputs[0].logprobs else None
                if lp:
                    for logp in lp.values():
                        tok = getattr(logp, "decoded_token", None)
                        top.append([tok, round(logp.logprob, 4)])
                        if tok in probs:
                            probs[tok] = math.exp(logp.logprob)
                pred = max(probs, key=probs.get)
                rows.append({
                    "id": s.id, "mode": mode, "pred_letter": pred, "probs": probs,
                    "answer": s.answer, "choices": s.choices,
                    "finish_reason": o.outputs[0].finish_reason if o.outputs else None,
                    "top": top,
                    "sum_probs": round(sum(probs.values()), 4),
                })
            print(f"  [{mode}] {min(b0+args.batch_size, len(todo))}/{len(todo)}", flush=True)
        mode_dir = out_dir / mode
        mode_dir.mkdir(exist_ok=True)
        atomic_write_json(mode_dir / "rows.json", rows)
        print(f"[{mode}] {len(rows)} 题  {time.time()-t_start:.1f}s", flush=True)

    atomic_write_json(out_dir / "run_meta.json", {
        "model_path": args.model_path, "modes": args.modes, "n_samples": len(samples),
        "pred_dir": args.pred_dir,
    })
    print(f"[done] -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
