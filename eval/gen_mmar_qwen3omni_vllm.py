"""Qwen3-Omni-30B-A3B-Thinking 的 MMAR 评测（vLLM 离线批量版）。

与 eval/gen_mmar_qwen3omni.py 输出格式一致（predictions.json / detail.jsonl / run_meta.json），
直接复用 extract_answer 抓 thinking 后的最终选项，用 eval/score_mmar.py 官方 string_match 打分。
vLLM 支持连续批处理，比 HF generate 快一个数量级。

用法：
  CUDA_VISIBLE_DEVICES=1,2 python eval/gen_mmar_qwen3omni_vllm.py \
      --model-path /ssd/common/LLMs/Qwen3-Omni-30B-A3B-Thinking \
      --out /ssd/yanjc/results/mmar/qwen3omni-thinking --tp 2 --gpu-mem-util 0.52
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))

from gen_mmar_qwen3omni import atomic_write_json, extract_answer, load_wav_16k  # noqa: E402
from mmar_data import load_mmar  # noqa: E402
from prompts import DEFAULT_PRESET, build_prompt  # noqa: E402

DEFAULT_META = "/ssd/yanjc/Data/audio/mmar/meta/MMAR-meta.json"
DEFAULT_AUDIO_ROOT = "/ssd/yanjc/Data/audio/mmar/extract"


def build_chat_text(prompt: str) -> str:
    # 与 Qwen3-Omni chat template 完全一致：音频占位在前，文本在后
    return (
        "<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|>"
        + prompt
        + "<|im_end|>\n<|im_start|>assistant\n"
    )


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", default="/ssd/common/LLMs/Qwen3-Omni-30B-A3B-Thinking")
    p.add_argument("--meta", default=DEFAULT_META)
    p.add_argument("--audio-root", default=DEFAULT_AUDIO_ROOT)
    p.add_argument("--out", required=True)
    p.add_argument("--preset", default=DEFAULT_PRESET)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--ids", nargs="*", default=None)
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument("--do-sample", action="store_true")
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--tp", type=int, default=2)
    p.add_argument("--gpu-mem-util", type=float, default=0.52)
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--save-every", type=int, default=20)
    p.add_argument("--max-num-seqs", type=int, default=16)
    p.add_argument("--no-resume", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "predictions.json"
    detail_path = out_dir / "detail.jsonl"

    samples = load_mmar(args.meta, args.audio_root, limit=args.limit, ids=args.ids)
    print(f"[data] {len(samples)} 题", flush=True)

    done = {}
    if pred_path.exists() and not args.no_resume:
        for rec in json.loads(pred_path.read_text(encoding="utf-8")):
            if str(rec.get("model_prediction") or "").strip():
                done[rec["id"]] = rec
        print(f"[resume] 已完成 {len(done)} 条", flush=True)
    todo = [s for s in samples if s.id not in done]

    from vllm import LLM, SamplingParams
    t0 = time.time()
    llm = LLM(
        model=args.model_path,
        tensor_parallel_size=args.tp,
        dtype="bfloat16",
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_mem_util,
        limit_mm_per_prompt={"audio": 1},
        max_num_seqs=args.max_num_seqs,
        trust_remote_code=False,
        enforce_eager=False,
        disable_custom_all_reduce=True,
    )
    print(f"[model] vLLM loaded in {time.time()-t0:.1f}s", flush=True)

    sp_kwargs = dict(max_tokens=args.max_new_tokens, temperature=0.0)
    if args.do_sample:
        sp_kwargs = dict(max_tokens=args.max_new_tokens, temperature=args.temperature,
                         top_p=args.top_p, top_k=args.top_k)
    sampling = SamplingParams(**sp_kwargs)

    results = dict(done)
    detail_f = detail_path.open("a" if done and not args.no_resume else "w", encoding="utf-8")
    t_start = time.time()
    n_new = 0
    for b0 in range(0, len(todo), args.batch_size):
        batch = todo[b0:b0 + args.batch_size]
        reqs = []
        for s in batch:
            prompt = build_prompt(s.question, s.choices, args.preset)
            wav = load_wav_16k(s.audio)
            reqs.append({
                "prompt": build_chat_text(prompt),
                "multi_modal_data": {"audio": wav},
            })
        outs = llm.generate(reqs, sampling)
        for s, prompt_obj, o in zip(batch, reqs, outs):
            raw_text = o.outputs[0].text if o.outputs else ""
            norm_text, norm_meta = extract_answer(raw_text, s.choices)
            rec = dict(s.raw)
            rec["model_prediction"] = norm_text
            rec["model_prediction_raw"] = raw_text
            results[s.id] = rec
            detail_f.write(json.dumps({
                "id": s.id, "modality": s.modality, "category": s.category,
                "prompt": prompt_obj["prompt"], "prediction": norm_text,
                "prediction_raw": raw_text,
                "pred_letter": norm_meta["pred_letter"],
                "expanded": norm_meta["expanded_letter"],
                "answer": s.answer,
                "n_tokens": len(o.outputs[0].token_ids) if o.outputs else 0,
                "finish_reason": o.outputs[0].finish_reason if o.outputs else None,
                "seconds": round(time.time() - t_start, 1),
            }, ensure_ascii=False) + "\n")
            n_new += 1
        detail_f.flush()
        atomic_write_json(pred_path, list(results.values()))
        elapsed = time.time() - t_start
        eta = elapsed / n_new * (len(todo) - n_new)
        print(f"[gen] {len(results)}/{len(samples)}  {elapsed/n_new:.2f}s/题  ETA {eta/60:.1f}min",
              flush=True)

    detail_f.close()
    atomic_write_json(pred_path, list(results.values()))
    atomic_write_json(out_dir / "run_meta.json", {
        "adapter": "qwen3omni-thinking-vllm", "model_path": args.model_path,
        "preset": args.preset, "n_samples": len(samples), "n_done": len(results),
        "decode": {"max_new_tokens": args.max_new_tokens, "do_sample": args.do_sample},
        "tp": args.tp, "elapsed_sec": round(time.time() - t_start, 1),
    })
    print(f"[done] {len(results)} 条 -> {pred_path}", flush=True)


if __name__ == "__main__":
    main()
