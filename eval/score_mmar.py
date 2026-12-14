"""按 MMAR 官方口径打分。

计分逻辑**不在这里重写**——直接 import 官方 `code/evaluation.py` 里的 `string_match`，
保证与榜单同一套判定。本脚本只负责把官方逐条判定汇总成机器可读的 json，
并额外跑一遍官方脚本做交叉核对。

用法：
  python eval/score_mmar.py --pred <运行目录>/predictions.json --out <运行目录>/score.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

OFFICIAL_SCRIPT = Path("/ssd/yanjc/Data/audio/mmar/meta/evaluation.py")


def load_official_match():
    spec = importlib.util.spec_from_file_location("mmar_official_eval", OFFICIAL_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.string_match


def acc_block(correct: int, total: int) -> dict:
    return {"correct": correct, "total": total, "acc": round(100 * correct / total, 2) if total else 0.0}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True, help="gen_mmar.py 产出的 predictions.json")
    ap.add_argument("--out", default=None, help="汇总 json 输出路径，默认与 pred 同目录 score.json")
    ap.add_argument("--no-official", action="store_true", help="不跑官方脚本交叉核对")
    args = ap.parse_args()

    data = json.loads(Path(args.pred).read_text(encoding="utf-8"))
    match = load_official_match()

    by_mod: dict[str, list[int]] = {}
    by_cat: dict[str, list[int]] = {}
    by_sub: dict[str, list[int]] = {}
    n_correct = n_total = n_empty = 0

    for rec in data:
        pred = rec.get("model_prediction")
        if pred is None:
            continue
        if not str(pred).strip():
            n_empty += 1
        ok = int(match(rec["answer"], str(pred), rec["choices"]))
        n_correct += ok
        n_total += 1
        for table, key in (
            (by_mod, rec.get("modality", "")),
            (by_cat, rec.get("category", "")),
            (by_sub, rec.get("sub-category") or ""),
        ):
            cell = table.setdefault(key, [0, 0])
            cell[0] += ok
            cell[1] += 1

    summary = {
        "n": n_total,
        "overall": acc_block(n_correct, n_total),
        "empty_predictions": n_empty,
        "by_modality": {k: acc_block(*v) for k, v in sorted(by_mod.items())},
        "by_category": {k: acc_block(*v) for k, v in sorted(by_cat.items())},
        "by_sub_category": {k: acc_block(*v) for k, v in sorted(by_sub.items())},
    }

    out = Path(args.out) if args.out else Path(args.pred).with_name("score.json")
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"Overall: {summary['overall']['acc']:.2f}%  ({n_correct}/{n_total})")
    print(f"空预测: {n_empty}")
    print("Modality:")
    for k, v in summary["by_modality"].items():
        print(f"  {k:26s} {v['acc']:6.2f}%  ({v['correct']}/{v['total']})")
    print("Category:")
    for k, v in summary["by_category"].items():
        print(f"  {k:26s} {v['acc']:6.2f}%  ({v['correct']}/{v['total']})")

    # 交叉核对：官方脚本自己打印一份，确认我们没改判定口径
    if not args.no_official:
        print("\n=== 官方脚本输出（交叉核对）===")
        subprocess.run([sys.executable, str(OFFICIAL_SCRIPT), "--input", str(args.pred)], check=False)

    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
