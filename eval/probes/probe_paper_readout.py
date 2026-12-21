"""按 arXiv 2610.03935 Appendix F.1 模板做 First-Token Decision Readout 探针。

支持 MMAR 全部 1000 题（2–6 选项，标签 A–F 均为单 token）。
模式：
  direct_plain : 论文原样 plain prompt（无 chat），body + "The correct answer is ("
  direct_chat  : chat template 包住同一 body，assistant 以答案前缀开头
  chain_end    : chat template，assistant = reasoning + "\nThe correct answer is ("

用法：
  CUDA_VISIBLE_DEVICES=1,2 python eval/probes/probe_paper_readout.py \
      --out /home/yanjc/awlt_results/paper-probe --modes direct_plain direct_chat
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
sys.path.insert(0, str(ROOT / "eval" / "probes"))

from mmar_data import load_mmar  # noqa: E402
from gen_mmar_qwen3omni import atomic_write_json, load_wav_16k  # noqa: E402
from paper_template import (  # noqa: E402
    ANSWER_PREFIX, chat_prefix, chain_end_prompt, labels_for, paper_body, paper_readout_prompt,
)

DEFAULT_META = "/ssd/yanjc/Data/audio/mmar/meta/MMAR-meta.json"
DEFAULT_AUDIO_ROOT = "/ssd/yanjc/Data/audio/mmar/extract"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", default="/ssd/common/LLMs/Qwen3-Omni-30B-A3B-Thinking")
    p.add_argument("--meta", default=DEFAULT_META)
    p.add_argument("--audio-root", default=DEFAULT_AUDIO_ROOT)
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--modes", nargs="+", default=["direct_plain", "direct_chat"],
                   choices=["direct_plain", "direct_chat", "chain_end", "chain_natural"])
    p.add_argument("--chains", default=None, help="chain_end 用的 chains.json")
    p.add_argument("--four-choice-only", action="store_true")
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--tp", type=int, default=2)
    p.add_argument("--gpu-mem-util", type=float, default=0.48)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-num-seqs", type=int, default=8)
    return p.parse_args()


def load_chains(path):
    if not path:
        return {}
    chains = json.loads(Path(path).read_text(encoding="utf-8"))
    out = {}
    for sid, cs in chains.items():
        out[sid] = []
        for raw in cs:
            r = raw.split("</think>")[0] + "</think>" if "</think>" in raw else raw.strip()
            out[sid].append(r)
    return out


def main():
    args = parse_args()
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    samples = load_mmar(args.meta, args.audio_root, limit=args.limit)
    if args.four_choice_only:
        samples = [s for s in samples if len(s.choices) == 4]
    samples = [s for s in samples if 2 <= len(s.choices) <= 6]
    print(f"[data] {len(samples)} 题", flush=True)
    chains = load_chains(args.chains) if any(m.startswith("chain_") for m in args.modes) else {}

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

    for mode in args.modes:
        t_start = time.time()
        if mode.startswith("chain_"):
            todo = [s for s in samples if chains.get(s.id)]
        else:
            todo = samples
        rows = []
        for b0 in range(0, len(todo), args.batch_size):
            batch = todo[b0:b0 + args.batch_size]
            reqs = []
            for s in batch:
                if mode == "direct_plain":
                    text = paper_readout_prompt(s.question, s.choices)
                elif mode == "direct_chat":
                    text = chat_prefix(paper_body(s.question, s.choices)) + ANSWER_PREFIX
                else:
                    text = chain_end_prompt(s.question, s.choices, chains[s.id][0],
                                            natural=(mode == "chain_natural"))
                reqs.append({"prompt": text,
                             "multi_modal_data": {"audio": load_wav_16k(s.audio)}})
            # 每个样本的标签集合可能不同（2–6 选项），按样本分别设置 structured choices
            # vLLM 的 SamplingParams 是全局的：用 A–F 六个标签统一约束，再在结果里只保留有效标签
            sampling = SamplingParams(
                max_tokens=1, temperature=1.0, logprobs=6,
                structured_outputs=StructuredOutputsParams(choice=list("ABCDEF")),
            )
            outs = llm.generate(reqs, sampling)
            for s, o in zip(batch, outs):
                labs = labels_for(s.choices)
                probs = {L: 0.0 for L in labs}
                lp = o.outputs[0].logprobs[0] if o.outputs and o.outputs[0].logprobs else None
                if lp:
                    for logp in lp.values():
                        tok = getattr(logp, "decoded_token", None)
                        if tok in probs:
                            probs[tok] = math.exp(logp.logprob)
                # 只在有效标签上重新归一化（论文 Eq.11 只在 valid options 上 softmax）
                tot = sum(probs.values())
                if tot > 0:
                    probs = {k: v / tot for k, v in probs.items()}
                pred = max(probs, key=probs.get)
                rows.append({
                    "id": s.id, "mode": mode, "pred_letter": pred, "probs": probs,
                    "answer": s.answer, "choices": s.choices,
                    "finish_reason": o.outputs[0].finish_reason if o.outputs else None,
                })
        mode_dir = out_dir / mode; mode_dir.mkdir(exist_ok=True)
        atomic_write_json(mode_dir / "rows.json", rows)
        print(f"[{mode}] {len(rows)} 题 {time.time()-t_start:.1f}s", flush=True)

    atomic_write_json(out_dir / "run_meta.json", {
        "model_path": args.model_path, "modes": args.modes, "n": len(samples),
        "chains": args.chains,
    })
    print(f"[done] -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
