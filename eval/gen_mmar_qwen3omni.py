"""Qwen3-Omni-30B-A3B-Thinking 的 MMAR 生成式评测。

题面与 SALMONN 基线同一套（eval/prompts.py 的 letter_text preset），
对话结构按 Qwen3-Omni 官方用法：audio 内容 + text 指令，走 chat template。
输出保存为 gen_mmar.py 同格式（predictions.json / detail.jsonl / run_meta.json），
可直接用 eval/score_mmar.py 按官方 string_match 打分。

用法：
  CUDA_VISIBLE_DEVICES=0 python eval/gen_mmar_qwen3omni.py \
      --model-path /ssd/common/LLMs/Qwen3-Omni-30B-A3B-Thinking \
      --out /ssd/yanjc/results/mmar/qwen3omni-thinking --limit 20
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))

from mmar_data import load_mmar  # noqa: E402
from normalize import normalize  # noqa: E402
from prompts import DEFAULT_PRESET, build_prompt  # noqa: E402

DEFAULT_META = "/ssd/yanjc/Data/audio/mmar/meta/MMAR-meta.json"
DEFAULT_AUDIO_ROOT = "/ssd/yanjc/Data/audio/mmar/extract"


def load_wav_16k(path: str):
    """读 wav → 16 kHz 单声道 float32（Qwen3-Omni 的 WhisperFeatureExtractor 期望 16k）。"""
    from scipy.io import wavfile
    from scipy.signal import resample_poly

    sr, data = wavfile.read(path)
    if data.dtype == np.int16:
        data = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        data = data.astype(np.float32) / 2147483648.0
    else:
        data = data.astype(np.float32)
    if data.ndim == 2:
        data = data.mean(axis=1)
    if sr != 16000:
        from math import gcd
        g = gcd(int(sr), 16000)
        data = resample_poly(data, 16000 // g, int(sr) // g).astype(np.float32)
    return data


_ANS_PATS = [
    re.compile(r"(?is)(?:final\s+)?answer\s*(?:is|:)\s*[*_\"']*\(?([A-Da-d])\)?"),
    re.compile(r"(?is)\(([A-Da-d])\)\s*\*\*?\s*$"),
    re.compile(r"(?is)\b([A-Da-d])\)?\s*(?:is\s+)?the\s+correct"),
]


def extract_answer(raw_text: str, choices: list[str]) -> tuple[str, dict]:
    """从 thinking 模型的 CoT 输出里抽出最终选项。

    先找显式答案标记（Answer: X / (X) 结尾等），取最后一处；找不到时退回到
    最后一个 "(X)" 或行首单字母。返回 (给官方 scorer 的文本, 元信息)。
    """
    raw = (raw_text or "").strip()
    letter = None
    marker = None
    # 1) 显式答案标记，取最后一次出现（CoT 里可能先自己提过选项）
    for pat in _ANS_PATS[:1]:
        ms = list(pat.finditer(raw))
        if ms:
            letter = ms[-1].group(1).upper(); marker = "answer_marker"
    # 2) 最后一个 "(X)"
    if letter is None:
        ms = list(re.finditer(r"\(([A-Da-d])\)", raw))
        if ms:
            letter = ms[-1].group(1).upper(); marker = "last_paren"
    # 3) 最后一行/句里的行首字母
    if letter is None:
        for line in reversed(raw.replace("\n", " ").split(". ")):
            m = re.match(r"\s*\*{0,2}([A-Da-d])\b", line)
            if m:
                letter = m.group(1).upper(); marker = "leading_letter"; break
    idx = None
    if letter is not None and letter in "ABCD":
        idx = "ABCD".index(letter)
        if idx >= len(choices):
            idx = None
    if idx is None:
        return raw, {"pred_letter": letter, "answer_source": marker, "expanded_letter": False}
    text = str(choices[idx])
    return text, {"pred_letter": letter, "answer_source": marker, "expanded_letter": True}


def atomic_write_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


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
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float16"))
    p.add_argument("--save-every", type=int, default=20)
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--attn", default="sdpa", choices=("sdpa", "eager", "flash_attention_2"))
    p.add_argument("--gpu-mem-gb", type=float, default=None, help="每张可见 GPU 的显存上限（GiB），配合 device_map=auto 分摊")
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

    from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor
    t0 = time.time()
    processor = Qwen3OmniMoeProcessor.from_pretrained(args.model_path)
    dtype = getattr(torch, args.dtype)
    load_kwargs = dict(dtype=dtype, device_map="auto", attn_implementation=args.attn)
    if args.gpu_mem_gb:
        n_gpu = torch.cuda.device_count()
        mm = {i: f"{args.gpu_mem_gb}GiB" for i in range(n_gpu)}
        mm["cpu"] = "64GiB"
        load_kwargs["max_memory"] = mm
    model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(args.model_path, **load_kwargs)
    model.eval()
    print(f"[model] loaded in {time.time()-t0:.1f}s; device={model.device}", flush=True)
    if hasattr(model, "disable_talker"):
        try:
            model.disable_talker()
        except Exception:
            pass

    results = dict(done)
    detail_f = detail_path.open("a" if done and not args.no_resume else "w", encoding="utf-8")
    t_start = time.time()
    n_new = 0
    for i, s in enumerate(samples, 1):
        if s.id in results:
            continue
        prompt = build_prompt(s.question, s.choices, args.preset)
        conversation = [{
            "role": "user",
            "content": [
                {"type": "audio", "audio": s.audio},
                {"type": "text", "text": prompt},
            ],
        }]
        text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
        wav = load_wav_16k(s.audio)
        inputs = processor(text=text, audio=[wav], return_tensors="pt", padding=True)
        # processor 给的音频特征是 float32，模型权重是 bf16，必须对齐 dtype
        inputs = {
            k: (v.to(model.device, dtype=dtype) if torch.is_tensor(v) and v.is_floating_point() else v.to(model.device))
            for k, v in inputs.items()
        }
        t1 = time.time()
        err = None
        try:
            with torch.inference_mode():
                gen_kwargs = dict(
                    return_audio=False,
                    thinker_max_new_tokens=args.max_new_tokens,
                    use_audio_in_video=False,
                )
                if args.do_sample:
                    gen_kwargs.update(thinker_do_sample=True, thinker_temperature=args.temperature,
                                      thinker_top_p=args.top_p, thinker_top_k=args.top_k)
                else:
                    gen_kwargs.update(thinker_do_sample=False)
                out = model.generate(**inputs, **gen_kwargs)
            # generate returns (thinker_result, audio) when return_audio=False
            thinker_result = out[0] if isinstance(out, tuple) else out
            seq = getattr(thinker_result, "sequences", thinker_result)
            new_ids = seq[:, inputs["input_ids"].shape[1]:]
            raw_text = processor.batch_decode(new_ids, skip_special_tokens=True,
                                               clean_up_tokenization_spaces=False)[0]
        except Exception as exc:  # 单题失败不中断
            raw_text, err = "", f"{type(exc).__name__}: {exc}"
        dt = time.time() - t1

        # 思考模型会先输出 reasoning 再给答案：抽出最终选项，展开成选项原文计分
        norm_text, norm_meta = extract_answer(raw_text, s.choices)
        rec = dict(s.raw)
        rec["model_prediction"] = norm_text
        rec["model_prediction_raw"] = raw_text
        results[s.id] = rec
        detail_f.write(json.dumps({
            "id": s.id, "modality": s.modality, "category": s.category,
            "prompt": prompt, "prediction": norm_text, "prediction_raw": raw_text,
            "pred_letter": norm_meta["pred_letter"], "expanded": norm_meta["expanded_letter"],
            "answer": s.answer, "seconds": round(dt, 2), "error": err,
        }, ensure_ascii=False) + "\n")
        detail_f.flush()
        n_new += 1
        if n_new % 10 == 0 or i == len(samples):
            elapsed = time.time() - t_start
            eta = elapsed / n_new * (len(samples) - len(results))
            print(f"[gen] {len(results)}/{len(samples)}  {elapsed/n_new:.1f}s/题  ETA {eta/60:.1f}min",
                  flush=True)
        if n_new % args.save_every == 0:
            atomic_write_json(pred_path, list(results.values()))

    detail_f.close()
    atomic_write_json(pred_path, list(results.values()))
    atomic_write_json(out_dir / "run_meta.json", {
        "adapter": "qwen3omni-thinking", "model_path": args.model_path,
        "preset": args.preset, "n_samples": len(samples), "n_done": len(results),
        "decode": {"max_new_tokens": args.max_new_tokens, "do_sample": args.do_sample},
        "elapsed_sec": round(time.time() - t_start, 1),
    })
    print(f"[done] {len(results)} 条 -> {pred_path}", flush=True)


if __name__ == "__main__":
    main()
