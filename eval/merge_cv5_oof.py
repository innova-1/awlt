"""把 5 折各自的 per_r.json 合并成一份 812 题的 OOF 预测文件。

每折的测试集按 video_id 分组互斥，合并后每题恰好出现一次。
输出格式与 eval_loop.py 的 per_r.json 相同，可直接喂给
analyze_loop_routing.py / stability_loop_routing.py。

用法：
  python eval/merge_cv5_oof.py --inputs fold0.per_r.json ... fold4.per_r.json \
      --out /ssd/yanjc/results/anchor/loop_cv5_oof.per_r.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    merged = None
    seen = {}
    per_fold = []
    for p in args.inputs:
        d = json.loads(Path(p).read_text(encoding="utf-8"))
        Rs = sorted(d["R"], key=int)
        n = len(d["R"][Rs[0]])
        per_fold.append((p, n))
        ids = [row["id"] for row in d["R"][Rs[0]]]
        for i in ids:
            if i in seen:
                raise SystemExit(f"重复 id {i}: {seen[i]} vs {p}")
            seen[i] = p
        if merged is None:
            merged = {"ckpt": "cv5_oof", "loop_k": d.get("loop_k"),
                      "loop_r": d.get("loop_r"), "lora_r": d.get("lora_r"),
                      "share_steps": d.get("share_steps", False),
                      "R": {r: [] for r in Rs}}
        for r in Rs:
            merged["R"][r].extend(d["R"][r])

    n_total = len(merged["R"][sorted(merged["R"], key=int)[0]])
    for p, n in per_fold:
        print(f"  {p}: {n}")
    print(f"[merge] 总计 {n_total} 题（唯一 id {len(seen)}）")
    for r in merged["R"]:
        merged["R"][r].sort(key=lambda row: row["id"])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(merged, ensure_ascii=False), encoding="utf-8")
    print(f"[done] -> {args.out}")


if __name__ == "__main__":
    main()
