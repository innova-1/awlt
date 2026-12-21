"""按 arXiv 2610.03935 F.1 模板生成 teacher thinking 链（Qwen3-Omni-Thinking，vLLM）。

同一 paper body（State/Question/Options）用 chat template 包住以触发 thinking，
temperature=1.0（Table 9），max_new_tokens=4096（thinking budget），每题 n=2 条独立链。
保存 chains.json: {id: [raw1, raw2]}，chains_meta.json: {id: [{n_tokens, finish_reason}, ...]}。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "eval" / "probes"))

from mmar_data import load_mmar  # noqa: E402
from gen_mmar_qwen3omni import atomic_write_json, load_wav_16k  # noqa: E402
from paper_template import chat_prefix, paper_body  # noqa: E402

DEFAULT_META = "/ssd/yanjc/Data/audio/mmar/meta/MMAR-meta.json"
DEFAULT_AUDIO_ROOT = "/ssd/yanjc/Data/audio/mmar/extract"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", default="/ssd/common/LLMs/Qwen3-Omni-30B-A3B-Thinking")
    p.add_argument("--meta", default=DEFAULT_META)
    p.add_argument("--audio-root", default=DEFAULT_AUDIO_ROOT)
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--four-choice-only", action="store_true")
    p.add_argument("--n-chains", type=int, default=2)
    p.add_argument("--max-new-tokens", type=int, default=4096)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--top-k", type=int, default=-1)
    p.add_argument("--tp", type=int, default=2)
    p.add_argument("--gpu-mem-util", type=float, default=0.52)
    p.add_argument("--max-model-len", type=int, default=6144)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-num-seqs", type=int, default=16)
    p.add_argument("--seed", type=int, default=1234)
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    chains_path = out_dir / "chains.json"
    meta_path = out_dir / "chains_meta.json"
    samples = load_mmar(args.meta, args.audio_root, limit=args.limit)
    if args.four_choice_only:
        samples = [s for s in samples if len(s.choices) == 4]
    samples = [s for s in samples if 2 <= len(s.choices) <= 6]
    chains = json.loads(chains_path.read_text(encoding="utf-8")) if chains_path.exists() else {}
    metas = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    todo = [s for s in samples if s.id not in chains]
    print(f"[data] {len(samples)} 题, 已完成 {len(chains)}, 待跑 {len(todo)}", flush=True)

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
        top_p=args.top_p, top_k=args.top_k, seed=args.seed,
    )
    t_start = time.time(); n_new = 0
    for b0 in range(0, len(todo), args.batch_size):
        batch = todo[b0:b0 + args.batch_size]
        reqs = [{"prompt": chat_prefix(paper_body(s.question, s.choices)),
                 "multi_modal_data": {"audio": load_wav_16k(s.audio)}} for s in batch]
        outs = llm.generate(reqs, sampling)
        for s, o in zip(batch, outs):
            chains[s.id] = [x.text for x in o.outputs]
            metas[s.id] = [{"n_tokens": len(x.token_ids), "finish_reason": x.finish_reason}
                           for x in o.outputs]
            n_new += 1
        if (b0 // args.batch_size) % 4 == 0:
            atomic_write_json(chains_path, chains)
            atomic_write_json(meta_path, metas)
            el = time.time() - t_start
            print(f"[gen] {len(chains)}/{len(samples)} {el/max(1,n_new):.2f}s/题 "
                  f"ETA {(len(todo)-n_new)*el/max(1,n_new)/60:.1f}min", flush=True)
    atomic_write_json(chains_path, chains)
    atomic_write_json(meta_path, metas)
    print(f"[done] {len(chains)} 条 -> {chains_path} ({time.time()-t_start:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
