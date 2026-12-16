"""在 MMAR 上跑"首 token 决策读出"，产出可直接进官方 scorer 的 predictions.json。

与 gen_mmar.py 的区别只有一处：不 generate，而是各题一次前向取末位 logits。
其余（断点续跑、原子写、detail.jsonl）保持一致，便于两条线对比。

记录里同时保留：
  model_prediction        展开后的选项原文（官方 scorer 吃这个）
  model_prediction_letter 读出的字母
  probs                   各选项概率（算 ECE / Brier 用）

用法：
  CUDA_VISIBLE_DEVICES=3 python eval/gen_mmar_readout.py \
    --model-path /ssd/yanjc/models/SALMONN-2-8B \
    --out /ssd/yanjc/results/mmar/readout-zero
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from adapters import build_adapter  # noqa: E402
from mmar_data import coverage, load_mmar  # noqa: E402
from prompts import build_prompt  # noqa: E402
from readout import build_readout_prompt, get_alphabet, resolve_label_ids  # noqa: E402

DEFAULT_META = "/ssd/yanjc/Data/audio/mmar/meta/MMAR-meta.json"
DEFAULT_AUDIO_ROOT = "/ssd/yanjc/Data/audio/mmar/extract"
MAX_OPTIONS = 8


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MMAR first-token readout")
    p.add_argument("--model", default="salmonn2")
    p.add_argument("--model-path", required=True)
    p.add_argument("--meta", default=DEFAULT_META)
    p.add_argument("--audio-root", default=DEFAULT_AUDIO_ROOT)
    p.add_argument("--out", required=True)
    p.add_argument("--tail", default="The correct answer is (",
                   help="答案前缀，见 eval/readout.py")
    p.add_argument("--prompt-style", choices=("readout", "generative"), default="readout",
                   help="readout=论文式题面；generative=与生成式逐字一致的题面")
    p.add_argument("--preset", default="letter_text",
                   help="--prompt-style generative 时使用哪套题面")
    p.add_argument("--paren", action="store_true", help="用 '(A' 形态的标签")
    p.add_argument("--alphabet", default="abcd",
                   help="选项标签字母表：abcd / xyz / qrst（见 eval/readout.py）")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--no-resume", action="store_true")
    return p.parse_args()


def atomic_write_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "predictions.json"
    detail_path = out_dir / "detail.jsonl"

    samples = load_mmar(args.meta, args.audio_root, limit=args.limit)
    print(f"[data] {len(samples)} 题  {json.dumps(coverage(samples), ensure_ascii=False)}")

    done: dict[str, dict] = {}
    if pred_path.exists() and not args.no_resume:
        for rec in json.loads(pred_path.read_text(encoding="utf-8")):
            if rec.get("model_prediction"):
                done[rec["id"]] = rec
        print(f"[resume] 已完成 {len(done)} 条")

    adapter = build_adapter(args.model, args.model_path, args.device, args.dtype)
    letters = get_alphabet(args.alphabet)
    label_ids = resolve_label_ids(adapter.processor.tokenizer, MAX_OPTIONS, paren=args.paren,
                                  alphabet=args.alphabet)
    print(f"[readout] 字母表 = {args.alphabet} {letters[:MAX_OPTIONS]}  "
          f"标签 id = {label_ids}  (paren={args.paren}, tail={args.tail!r})")

    results = dict(done)
    detail_f = detail_path.open("a" if done and not args.no_resume else "w", encoding="utf-8")
    t0_all = time.time()
    n_new = 0

    for i, s in enumerate(samples, 1):
        if s.id in results:
            continue

        if args.prompt_style == "generative":
            prompt = build_prompt(s.question, s.choices, args.preset,
                                  alphabet=args.alphabet)
        else:
            prompt = build_readout_prompt(s.question, s.choices, tail=args.tail,
                                          alphabet=args.alphabet)
        t0 = time.time()
        try:
            probs = adapter.forward_logits(s.audio, prompt, label_ids[: len(s.choices)])
            err = None
        except Exception as exc:
            probs, err = None, f"{type(exc).__name__}: {exc}"
        dt = time.time() - t0

        if probs is None:
            rec = dict(s.raw)
            rec.update({"model_prediction": "", "model_prediction_letter": None,
                        "probs": None, "error": err})
        else:
            k = max(range(len(probs)), key=lambda j: probs[j])
            letter = letters[k]
            rec = dict(s.raw)
            rec.update({
                "model_prediction": s.choices[k],       # 官方 scorer 吃原文
                "model_prediction_letter": letter,
                "probs": [round(p, 6) for p in probs],
                "error": None,
            })
        results[s.id] = rec

        detail_f.write(json.dumps({
            "id": s.id, "modality": s.modality, "category": s.category,
            "prompt": prompt, "probs": probs,
            "letter": rec.get("model_prediction_letter"),
            "answer": s.answer, "seconds": round(dt, 3), "error": err,
        }, ensure_ascii=False) + "\n")
        detail_f.flush()
        n_new += 1

        if n_new % 50 == 0 or i == len(samples):
            el = time.time() - t0_all
            print(f"[readout] {len(results)}/{len(samples)}  {el/n_new:.2f}s/题  "
                  f"剩余 {(len(samples)-len(results))*el/n_new/60:.1f}min", flush=True)
        if n_new % args.save_every == 0:
            atomic_write_json(pred_path, list(results.values()))

    detail_f.close()
    atomic_write_json(pred_path, list(results.values()))
    atomic_write_json(out_dir / "run_meta.json", {
        "adapter": args.model, "model_path": args.model_path,
        "tail": args.tail, "paren": args.paren, "alphabet": args.alphabet,
        "label_ids": label_ids, "n_samples": len(samples), "n_done": len(results),
        "elapsed_sec": round(time.time() - t0_all, 1),
    })
    print(f"[done] {len(results)} 条 -> {pred_path}")


if __name__ == "__main__":
    main()
