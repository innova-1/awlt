"""MMSU 生成式基线（官方题面 + 官方判分口径）。

题面与判分取自 MMSU 官方仓库 dingdongwang/MMSU：
  · 题面：mmsu_inference.py 的 instruction 模板
      "Choose the most suitable answer from options A, B, C, and D. "
      "You must respond with only A, B, C, or D."
      + "\n\nQuestion: {question}\n\n" + "A. ...\nB. ...\nC. ...\nD. ..."
  · 判分：mmsu_evaluation.py
      predict = response.strip().replace("\n", "")
      · 首字符是 A–D → 取首字符
      · 否则长度 >1 且倒数第二个字符是 A–D → 取倒数第二个
      · 都不是 → 格式错误，**从分母中跳过**
  最终把字母映射回选项文本与 answer_gt 做精确比较。

用法：
  python eval/gen_mmsu_official.py --limit 50
  python eval/gen_mmsu_official.py --dump /ssd/yanjc/results/anchor/mmsu_official_gen.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))

from adapters import Salmonn2Adapter  # noqa: E402

MMSU_ROOT = "/ssd/yanjc/Data/audio/mmsu"
INSTR = ("Choose the most suitable answer from options A, B, C, and D. "
         "You must respond with only A, B, C, or D.")
LETTERS = "ABCD"


def load_mmsu(limit: int | None = None, require_4: bool = False) -> list[dict]:
    rows = []
    for line in (Path(MMSU_ROOT) / "manifest.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        choices = r["choices"]
        if require_4 and any(c is None for c in choices):
            continue
        a = r.get("answer")
        if a is None:
            continue
        gold = None
        for i, c in enumerate(choices):
            if c is not None and c.strip() == a.strip():
                gold = i
                break
        if gold is None:
            continue
        rows.append({"id": r["id"], "audio": r["audio"], "question": r["question"],
                     "choices": ["" if c is None else c for c in choices],
                     "gold": gold, "answer": a})
        if limit and len(rows) >= limit:
            break
    return rows


def render_official(question: str, choices: list[str]) -> str:
    opts = "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(choices))
    return f"{INSTR}\n\nQuestion: {question}\n\n{opts}"


def parse_official(response: str) -> str | None:
    predict = response.strip().replace("\n", "")
    if predict and predict[0] in LETTERS:
        return predict[0]
    if len(predict) > 1 and predict[-2] in LETTERS:
        return predict[-2]
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default="/ssd/yanjc/models/SALMONN-2-8B")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--require-4", action="store_true", help="只在 4 个有效选项的 4547 条上评")
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--dump", default=None)
    args = ap.parse_args()

    rows = load_mmsu(args.limit, args.require_4)
    print(f"[data] MMSU {len(rows)} 条（require_4={args.require_4}）", flush=True)

    adapter = Salmonn2Adapter(args.model_path, device=args.device, dtype="bfloat16")
    adapter.load()

    ok = 0
    compared = 0
    skipped = 0
    secs = []
    out = []
    with torch.inference_mode():
        for i, r in enumerate(rows, 1):
            t0 = time.time()
            text = adapter.generate(r["audio"], render_official(r["question"], r["choices"]),
                                    max_new_tokens=args.max_new_tokens)
            secs.append(time.time() - t0)
            letter = parse_official(text)
            if letter is None:
                skipped += 1
                correct = False
            else:
                compared += 1
                correct = r["choices"][LETTERS.index(letter)].strip() == r["answer"].strip()
                ok += int(correct)
            out.append({"id": r["id"], "letter": letter, "correct": correct,
                        "gold": r["gold"], "raw": text})
            if i <= 5:
                print(f"  [样例 {i}] 输出={text!r} 字母={letter} 金标={LETTERS[r['gold']]}",
                      flush=True)
            if i % 100 == 0:
                print(f"  {i}/{len(rows)} ...", flush=True)

    n = len(rows)
    s = sorted(secs)
    print(f"\n=== MMSU 官方题面  n={n}  计入分母 {compared}  格式跳过 {skipped}")
    print(f"  官方口径准确率 {100*ok/compared if compared else 0:.2f}%  "
          f"（跳过也算错：{100*ok/n:.2f}%）")
    print(f"  中位 {1000*statistics.median(s):.0f} ms  全量 {sum(secs)/60:.1f} min")
    if args.dump:
        Path(args.dump).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
        print(f"  [dump] -> {args.dump}")


if __name__ == "__main__":
    main()
