"""MMSU 生成式基线：正常输出文本，不挂锚点、不加 LoRA。

用途：和论文报告的 69.5 对齐。MMAR 上我们用同一套题面得到 62.60%，这里换成 MMSU。

评分口径（MMSU 没有官方 scorer，这里明确写死，便于复核）：
  1. 输出开头若出现选项字母（A–D），按字母判；
  2. 否则看哪个选项文本原样出现在输出里，取最长的那个（避免短选项被误匹配）；
  3. 都没有则判错。
同时把前若干条原文打出来，方便人工核对解析是否正确。

用法：
  python eval/gen_mmsu.py --limit 1633 --dump /tmp/mmsu_gen.json
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))

from adapters import Salmonn2Adapter  # noqa: E402
from readout import LETTERS  # noqa: E402

MMSU_ROOT = "/ssd/yanjc/Data/audio/mmsu"
LETTER_RE = re.compile(r"^[\s\(\[\{]*([A-Da-d])[\s\)\]\}\.\:\,]")


def gold_index(choices, answer) -> int | None:
    if answer is None or any(c is None for c in choices):
        return None
    a = answer.strip()
    for i, c in enumerate(choices):
        if c.strip() == a:
            return i
    return None


def load_mmsu(limit: int | None = None) -> list[dict]:
    rows = []
    for line in (Path(MMSU_ROOT) / "manifest.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        g = gold_index(r["choices"], r["answer"])
        if g is None or not Path(r["audio"]).exists():
            continue
        rows.append({"id": r["id"], "audio": r["audio"], "question": r["question"],
                     "choices": r["choices"], "gold": g})
        if limit and len(rows) >= limit:
            break
    return rows


def render(question: str, choices: list[str]) -> str:
    opts = [f"({LETTERS[i]}) {c}" for i, c in enumerate(choices)]
    return (f"{question}\n" + "\n".join(opts) +
            "\n\nAnswer with the option's letter and its full text.")


def parse(text: str, choices: list[str]) -> int | None:
    m = LETTER_RE.match(text.strip())
    if m:
        i = "ABCD".index(m.group(1).upper())
        if i < len(choices):
            return i
    low = text.lower()
    best, best_i = 0, None
    for i, c in enumerate(choices):
        c2 = c.strip().lower()
        if c2 and c2 in low and len(c2) > best:
            best, best_i = len(c2), i
    return best_i


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default="/ssd/yanjc/models/SALMONN-2-8B")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--dump", default=None)
    args = ap.parse_args()

    rows = load_mmsu(args.limit)
    print(f"[data] MMSU {len(rows)} 条", flush=True)

    adapter = Salmonn2Adapter(args.model_path, device=args.device, dtype="bfloat16")
    adapter.load()

    ok = 0
    secs = []
    out = []
    for i, r in enumerate(rows, 1):
        t0 = time.time()
        text = adapter.generate(r["audio"], render(r["question"], r["choices"]),
                                max_new_tokens=args.max_new_tokens)
        secs.append(time.time() - t0)
        pred = parse(text, r["choices"])
        ok += pred == r["gold"]
        out.append({"id": r["id"], "pred": pred, "gold": r["gold"], "raw": text})
        if i <= 3:
            print(f"  [样例] 输出={text!r}  预测={pred}  金标={r['gold']}", flush=True)
        if i % 100 == 0:
            print(f"  {i}/{len(rows)} ...", flush=True)

    n = len(rows)
    s = sorted(secs)
    print(f"\n=== MMSU 生成式  n={n}")
    print(f"  准确率 {100*ok/n:.2f}%   中位 {1000*statistics.median(s):.0f} ms   "
          f"P95 {1000*s[int(0.95*n)]:.0f} ms   全量 {sum(secs)/60:.1f} min")
    parsed = sum(1 for o in out if o["pred"] is not None)
    print(f"  解析成功率 {100*parsed/n:.1f}%（解析失败的按错处理）")

    if args.dump:
        Path(args.dump).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
