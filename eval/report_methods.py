"""汇总不同读法的准确率与延迟，输出对比表。

输入是若干运行目录（每个目录含 predictions.json 与 detail.jsonl）。
准确率一律走 MMAR 官方 string_match，延迟取 detail.jsonl 里逐条的 `seconds`
（只计模型调用本身，不含模型加载与音频预处理之外的任何开销）。

用法：
  python eval/report_methods.py \
    --run 生成式:/ssd/yanjc/results/mmar/salmonn2-8b-lettertext \
    --run 读出(独立题面):/ssd/yanjc/results/mmar/readout-zero \
    --run 读出(对齐题面):/ssd/yanjc/results/mmar/readout-aligned
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import statistics
from pathlib import Path

OFFICIAL = "/ssd/yanjc/Data/audio/mmar/meta/evaluation.py"


def load_match():
    spec = importlib.util.spec_from_file_location("mmar_eval", OFFICIAL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.string_match


def pct(xs: list[float], q: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    i = min(len(s) - 1, int(round(q * (len(s) - 1))))
    return s[i]


def summarize(run_dir: Path, match) -> dict:
    preds = json.loads((run_dir / "predictions.json").read_text(encoding="utf-8"))
    ok = n = 0
    for r in preds:
        p = r.get("model_prediction")
        if p is None:
            continue
        n += 1
        ok += int(match(r["answer"], str(p), r["choices"]))

    secs: list[float] = []
    details = run_dir / "detail.jsonl"
    if details.exists():
        for line in details.open(encoding="utf-8"):
            rec = json.loads(line)
            if rec.get("seconds") is not None and not rec.get("error"):
                secs.append(float(rec["seconds"]))

    return {
        "dir": run_dir.name,
        "n": n,
        "acc": 100 * ok / n if n else 0.0,
        "mean": statistics.fmean(secs) if secs else 0.0,
        "median": statistics.median(secs) if secs else 0.0,
        "p95": pct(secs, 0.95),
        "total_min": sum(secs) / 60 if secs else 0.0,
        "n_timed": len(secs),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True,
                    help="标签:目录，可重复")
    args = ap.parse_args()

    match = load_match()
    rows = []
    for spec in args.run:
        label, _, path = spec.partition(":")
        s = summarize(Path(path), match)
        s["label"] = label
        rows.append(s)

    print("| 方法 | n | 准确率 | 单题均值 | 中位数 | P95 | 全量耗时 |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        print(f"| {r['label']} | {r['n']} | {r['acc']:.2f}% | "
              f"{r['mean']*1000:.0f} ms | {r['median']*1000:.0f} ms | "
              f"{r['p95']*1000:.0f} ms | {r['total_min']:.1f} min |")

    print("\n（延迟只计逐题模型调用；全量耗时按逐题之和累加，不含模型加载。）")


if __name__ == "__main__":
    main()
