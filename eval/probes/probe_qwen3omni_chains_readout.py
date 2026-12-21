"""对 gen_qwen3omni_chains.py 生成的 2 条采样链做链末读出（Eq. 11），输出 q̄=(q1+q2)/2。

用法：
  python eval/probes/probe_qwen3omni_chains_readout.py \
      --chains /home/yanjc/awlt_results/qwen3omni-chains/chains.json \
      --out /home/yanjc/awlt_results/qwen3omni-chains-readout \
      --suffix paper   # paper: +"\\nThe correct answer is ("  | natural: +"\\n\\n("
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


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", default="/ssd/common/LLMs/Qwen3-Omni-30B-A3B-Thinking")
    p.add_argument("--chains", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--suffix", default="paper", choices=["paper", "natural"])
    p.add_argument("--meta", default=DEFAULT_META)
    p.add_argument("--audio-root", default=DEFAULT_AUDIO_ROOT)
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--tp", type=int, default=2)
    p.add_argument("--gpu-mem-util", type=float, default=0.5)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-num-seqs", type=int, default=8)
    return p.parse_args()


def chain_reasoning(raw: str) -> str:
    if "</think>" in raw:
        return raw.split("</think>")[0] + "</think>"
    return raw.strip()


def main():
    args = parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    chains = json.loads(Path(args.chains).read_text(encoding="utf-8"))
    samples = load_mmar(args.meta, args.audio_root)
    samples = [s for s in samples if len(s.choices) == 4 and s.id in chains]
    print(f"[data] {len(samples)} 题 ({sum(len(chains[s.id]) for s in samples)} 条链)", flush=True)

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
    suffix = "\\nThe correct answer is (" if args.suffix == "paper" else "\\n\\n("
    suffix = "\nThe correct answer is (" if args.suffix == "paper" else "\n\n("

    reqs, meta = [], []
    for s in samples:
        opts = "\n".join(f"({LETTERS[i]}) {c}" for i, c in enumerate(s.choices))
        for ci, raw in enumerate(chains[s.id]):
            r = chain_reasoning(raw)
            prompt = (f"<|im_start|>user\n{AUDIO_PLACEHOLDER}{s.question}\n{opts}<|im_end|>\n"
                      f"<|im_start|>assistant\n{r}{suffix}")
            reqs.append({"prompt": prompt, "multi_modal_data": {"audio": load_wav_16k(s.audio)}})
            meta.append((s.id, ci))

    outs = []
    t_start = time.time()
    for b0 in range(0, len(reqs), args.batch_size):
        chunk = reqs[b0:b0 + args.batch_size]
        res = llm.generate(chunk, sampling)
        outs.extend(res)
        print(f"  {min(b0+args.batch_size, len(reqs))}/{len(reqs)}", flush=True)

    per_chain = {}
    for (sid, ci), o in zip(meta, outs):
        probs = {L: 0.0 for L in LETTERS}
        lp = o.outputs[0].logprobs[0] if o.outputs and o.outputs[0].logprobs else None
        if lp:
            for logp in lp.values():
                tok = getattr(logp, "decoded_token", None)
                if tok in probs:
                    probs[tok] = math.exp(logp.logprob)
        per_chain.setdefault(sid, {})[str(ci)] = probs

    rows = []
    for s in samples:
        pc = per_chain.get(s.id, {})
        qs = list(pc.values())
        if not qs:
            continue
        avg = {L: sum(q[L] for q in qs) / len(qs) for L in LETTERS}
        rows.append({
            "id": s.id, "answer": s.answer, "choices": s.choices,
            "q_avg": avg, "q_per_chain": pc,
            "pred_letter": max(avg, key=avg.get),
            "pred_per_chain": [max(q, key=q.get) for q in qs],
        })
    atomic_write_json(out_dir / "rows.json", rows)
    atomic_write_json(out_dir / "run_meta.json", {
        "chains": args.chains, "suffix": args.suffix, "n": len(rows),
        "elapsed_sec": round(time.time() - t_start, 1),
    })
    print(f"[done] {len(rows)} 题 -> {out_dir}/rows.json", flush=True)


if __name__ == "__main__":
    main()
