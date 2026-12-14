"""在 MMAR 上生成预测，产出官方 evaluation.py 可直接读取的 json。

用法：
  python eval/gen_mmar.py --model-path /ssd/yanjc/models/SALMONN-2-8B --out <目录>
  python eval/gen_mmar.py ... --limit 20 --preset text_only      # 冒烟/题面对比

产物（都在 --out 下）：
  predictions.json   MMAR meta 原样 + 每条的 `model_prediction`（官方脚本输入格式）
  detail.jsonl       逐条：题面、原始输出、耗时，便于事后归因
  run_meta.json      本次运行的全部参数与版本，用于复现

断点续跑：predictions.json 已存在时，默认跳过已完成 id（额外带上 --no-resume 可强制重跑）。
每完成 N 条原子写一次，中途被杀不丢进度。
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
from normalize import normalize  # noqa: E402
from prompts import DEFAULT_PRESET, build_prompt  # noqa: E402

DEFAULT_META = "/ssd/yanjc/Data/audio/mmar/meta/MMAR-meta.json"
DEFAULT_AUDIO_ROOT = "/ssd/yanjc/Data/audio/mmar/extract"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MMAR generation")
    p.add_argument("--model", default="salmonn2", help="适配器名，见 eval/adapters.py")
    p.add_argument("--model-path", required=True)
    p.add_argument("--meta", default=DEFAULT_META)
    p.add_argument("--audio-root", default=DEFAULT_AUDIO_ROOT)
    p.add_argument("--out", required=True)
    p.add_argument("--preset", default=DEFAULT_PRESET, help="题面 preset，见 eval/prompts.py")
    p.add_argument("--limit", type=int, default=None, help="只跑前 N 条（冒烟用）")
    p.add_argument("--ids", nargs="*", default=None, help="只跑指定 id")
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--do-sample", action="store_true")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float16", "float32"))
    p.add_argument("--save-every", type=int, default=50)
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

    samples = load_mmar(args.meta, args.audio_root, limit=args.limit, ids=args.ids)
    print(f"[data] {len(samples)} 题  {json.dumps(coverage(samples), ensure_ascii=False)}")

    # 断点续跑：只认**非空**预测。上一轮报错留下的空串必须重跑，
    # 否则一次异常就会被永久缓存成"已完成"。
    done: dict[str, dict] = {}
    if pred_path.exists() and not args.no_resume:
        for rec in json.loads(pred_path.read_text(encoding="utf-8")):
            if str(rec.get("model_prediction") or "").strip():
                done[rec["id"]] = rec
        print(f"[resume] 已完成 {len(done)} 条，跳过")

    adapter = build_adapter(args.model, args.model_path, args.device, args.dtype)
    print(f"[model] {args.model} loaded from {args.model_path}")

    results: dict[str, dict] = dict(done)
    detail_f = detail_path.open("a" if done and not args.no_resume else "w", encoding="utf-8")

    t_start = time.time()
    n_new = 0
    for i, s in enumerate(samples, 1):
        if s.id in results:
            continue

        prompt = build_prompt(s.question, s.choices, args.preset)
        t0 = time.time()
        try:
            text = adapter.generate(
                s.audio,
                prompt,
                max_new_tokens=args.max_new_tokens,
                do_sample=args.do_sample,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
            )
            err = None
        except Exception as exc:  # 单题失败不打断整轮，记下来最后一起看
            text, err = "", f"{type(exc).__name__}: {exc}"
        dt = time.time() - t0

        # 只回字母时展开成选项原文，否则官方 scorer 会因 cond1 失败记 0。
        # 展开是确定性的，不改变模型选中的选项（见 eval/normalize.py）。
        norm_text, norm_meta = normalize(text, s.choices)

        rec = dict(s.raw)
        rec["model_prediction"] = norm_text
        rec["model_prediction_raw"] = text
        results[s.id] = rec

        detail_f.write(json.dumps({
            "id": s.id,
            "modality": s.modality,
            "category": s.category,
            "prompt": prompt,
            "prediction": norm_text,
            "prediction_raw": text,
            "pred_letter": norm_meta["pred_letter"],
            "expanded": norm_meta["expanded_letter"],
            "answer": s.answer,
            "seconds": round(dt, 2),
            "error": err,
        }, ensure_ascii=False) + "\n")
        detail_f.flush()
        n_new += 1

        if n_new % 20 == 0 or i == len(samples):
            elapsed = time.time() - t_start
            eta = elapsed / n_new * (len(samples) - len(results))
            print(f"[gen] {len(results)}/{len(samples)}  {elapsed/n_new:.1f}s/题  ETA {eta/60:.1f}min",
                  flush=True)
        if n_new % args.save_every == 0:
            atomic_write_json(pred_path, list(results.values()))

    detail_f.close()
    atomic_write_json(pred_path, list(results.values()))

    run_meta = {
        "adapter": args.model,
        "model_path": args.model_path,
        "preset": args.preset,
        "meta": args.meta,
        "audio_root": args.audio_root,
        "n_samples": len(samples),
        "n_done": len(results),
        "decode": {
            "max_new_tokens": args.max_new_tokens,
            "do_sample": args.do_sample,
            "temperature": args.temperature if args.do_sample else None,
            "top_p": args.top_p if args.do_sample else None,
            "top_k": args.top_k if args.do_sample else None,
        },
        "elapsed_sec": round(time.time() - t_start, 1),
    }
    atomic_write_json(out_dir / "run_meta.json", run_meta)
    print(f"[done] {len(results)} 条 -> {pred_path}")


if __name__ == "__main__":
    main()
