"""对 gen_paper_chains.py 的 2 条链做链末读出（论文 F.1 模板 + chat 包装）。

对每条链：
  prompt = chat_prefix(paper_body) + reasoning_segment + "\nThe correct answer is ("
  reasoning_segment = 输出中 </think> 之前的部分 + "</think>"（截断链按原样）
在有效标签上归一化（Eq.11），两链平均 q̄。
保存 rows.json: [{id, choices, answer, q_avg, q_per_chain, pred_per_chain, trunc_chain, finish}]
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
    ANSWER_PREFIX, LETTERS, chain_end_prompt, labels_for,
)

DEFAULT_META = "/ssd/yanjc/Data/audio/mmar/meta/MMAR-meta.json"
DEFAULT_AUDIO_ROOT = "/ssd/yanjc/Data/audio/mmar/extract"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", default="/ssd/common/LLMs/Qwen3-Omni-30B-A3B-Thinking")
    p.add_argument("--chains", required=True)
    p.add_argument("--meta", default=DEFAULT_META)
    p.add_argument("--audio-root", default=DEFAULT_AUDIO_ROOT)
    p.add_argument("--out", required=True)
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--tp", type=int, default=2)
    p.add_argument("--gpu-mem-util", type=float, default=0.48)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-num-seqs", type=int, default=8)
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    chains = json.loads(Path(args.chains).read_text(encoding="utf-8"))
    meta_path = Path(args.chains).parent / "chains_meta.json"
    cmeta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    samples = load_mmar(args.meta, args.audio_root)
    samples = [s for s in samples if 2 <= len(s.choices) <= 6 and s.id in chains]
    print(f"[data] {len(samples)} 题", flush=True)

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
        max_tokens=1, temperature=1.0, logprobs=6,
        structured_outputs=StructuredOutputsParams(choice=list("ABCDEF")),
    )

    reqs, meta = [], []
    for s in samples:
        for ci, raw in enumerate(chains[s.id]):
            reasoning = raw.split("</think>")[0] + "</think>" if "</think>" in raw else raw
            prompt = chain_end_prompt(s.question, s.choices, reasoning)
            reqs.append({"prompt": prompt,
                         "multi_modal_data": {"audio": load_wav_16k(s.audio)}})
            meta.append((s.id, ci, "</think>" in raw))

    outs = []
    t_start = time.time()
    for b0 in range(0, len(reqs), args.batch_size):
        outs.extend(llm.generate(reqs[b0:b0 + args.batch_size], sampling))
        if (b0 // args.batch_size) % 20 == 0:
            print(f"  {min(b0+args.batch_size, len(reqs))}/{len(reqs)}", flush=True)

    per_chain = {}
    trunc_flags = {}
    for (sid, ci, has_end), o in zip(meta, outs):
        s = next(x for x in samples if x.id == sid) if False else None
        # labels are needed for renormalization; derive from probs keys in sample map below
        lp = o.outputs[0].logprobs[0] if o.outputs and o.outputs[0].logprobs else None
        raw_probs = {}
        if lp:
            for logp in lp.values():
                tok = getattr(logp, "decoded_token", None)
                if tok in LETTERS[:6]:
                    raw_probs[tok] = math.exp(logp.logprob)
        per_chain.setdefault(sid, {})[str(ci)] = raw_probs
        trunc_flags.setdefault(sid, {})[str(ci)] = not has_end

    rows = []
    for s in samples:
        labs = labels_for(s.choices)
        pc = {}
        for ci in range(len(chains[s.id])):
            raw = per_chain.get(s.id, {}).get(str(ci), {})
            p = {L: raw.get(L, 0.0) for L in labs}
            tot = sum(p.values())
            if tot > 0:
                p = {k: v / tot for k, v in p.items()}
            else:
                p = {k: 1.0 / len(labs) for k in labs}
            pc[str(ci)] = p
        qs = list(pc.values())
        avg = {L: sum(q[L] for q in qs) / len(qs) for L in labs}
        rows.append({
            "id": s.id, "answer": s.answer, "choices": s.choices,
            "q_avg": avg, "q_per_chain": pc,
            "pred_letter": max(avg, key=avg.get),
            "pred_per_chain": [max(q, key=q.get) for q in qs],
            "trunc_per_chain": [trunc_flags[s.id][str(ci)] for ci in range(len(chains[s.id]))],
            "finish_per_chain": [m.get("finish_reason") for m in cmeta.get(s.id, [])],
        })
    atomic_write_json(out_dir / "rows.json", rows)
    print(f"[done] {len(rows)} 题 -> {out_dir}/rows.json ({time.time()-t_start:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
