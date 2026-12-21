"""为 RRSD 生成 2 条采样 thinking 链（Qwen3-Omni-Thinking，vLLM）。

题面与 Qwen3-Omni MMAR 评测一致（letter_text preset），temperature=0.6/top_p=0.95/top_k=20，
每条题采样 n=2。输出 chains.json：{id: [raw1, raw2]}。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))

from mmar_data import load_mmar  # noqa: E402
from gen_mmar_qwen3omni import atomic_write_json, load_wav_16k  # noqa: E402
from prompts import DEFAULT_PRESET, build_prompt  # noqa: E402

DEFAULT_META = "/ssd/yanjc/Data/audio/mmar/meta/MMAR-meta.json"
DEFAULT_AUDIO_ROOT = "/ssd/yanjc/Data/audio/mmar/extract"
AUDIO_PLACEHOLDER = "<|audio_start|><|audio_pad|><|audio_end|>"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", default="/ssd/common/LLMs/Qwen3-Omni-30B-A3B-Thinking")
    p.add_argument("--meta", default=DEFAULT_META)
    p.add_argument("--audio-root", default=DEFAULT_AUDIO_ROOT)
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--n-chains", type=int, default=2)
    p.add_argument("--max-new-tokens", type=int, default=2048)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--tp", type=int, default=2)
    p.add_argument("--gpu-mem-util", type=float, default=0.55)
    p.add_argument("--max-model-len", type=int, default=4096)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-num-seqs", type=int, default=16)
    p.add_argument("--pred-dir", default="/ssd/yanjc/results/mmar/qwen3omni-thinking",
                   help="用其中 detail.jsonl 的 4 选项 id 过滤，保持与探针同一批题")
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "chains.json"
    samples = load_mmar(args.meta, args.audio_root, limit=args.limit)
    samples = [s for s in samples if len(s.choices) == 4]
    done = {}
    if out_path.exists():
        done = json.loads(out_path.read_text(encoding="utf-8"))
    todo = [s for s in samples if s.id not in done]
    print(f"[data] {len(samples)} 题, 已完成 {len(done)}, 待跑 {len(todo)}", flush=True)

    from vllm import LLM, SamplingParams
    t0 = time.time()
    llm = LLM(
        model=args.model_path, tensor_parallel_size=args.tp, dtype="bfloat16",
        max_model_len=args.max_model_len, gpu_memory_utilization=args.gpu_mem_util,
        limit_mm_per_prompt={"audio": 1}, max_num_seqs=args.max_num_seqs,
        disable_custom_all_reduce=True,
    )
    print(f"[model] loaded in {time.time()-t0:.1f}s", flush=True)
    sampling = SamplingParams(
        n=args.n_chains, max_tokens=args.max_new_tokens, temperature=args.temperature,
        top_p=args.top_p, top_k=args.top_k, seed=1234,
    )
    t_start = time.time()
    n_new = 0
    for b0 in range(0, len(todo), args.batch_size):
        batch = todo[b0:b0 + args.batch_size]
        reqs = []
        for s in batch:
            prompt = build_prompt(s.question, s.choices, DEFAULT_PRESET)
            text = (f"<|im_start|>user\n{AUDIO_PLACEHOLDER}{prompt}<|im_end|>\n"
                    f"<|im_start|>assistant\n")
            reqs.append({"prompt": text, "multi_modal_data": {"audio": load_wav_16k(s.audio)}})
        outs = llm.generate(reqs, sampling)
        for s, o in zip(batch, outs):
            done[s.id] = [x.text for x in o.outputs]
            n_new += 1
        if (b0 // args.batch_size) % 4 == 0:
            atomic_write_json(out_path, done)
            el = time.time() - t_start
            print(f"[gen] {len(done)}/{len(samples)} {el/n_new:.2f}s/题 ETA {(len(todo)-n_new)*el/n_new/60:.1f}min",
                  flush=True)
    atomic_write_json(out_path, done)
    print(f"[done] {len(done)} 条 -> {out_path}  ({time.time()-t_start:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
