"""合并 5 折隐空间思考 token（latent_thought.py）的测试预测，输出 OOF 指标。"""
from __future__ import annotations
import json, argparse
from pathlib import Path
import numpy as np

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="/ssd/yanjc/results/anchor/latent_thought_cv5_f")
    ap.add_argument("--out", default="/ssd/yanjc/results/anchor/latent_thought_cv5_oof.json")
    args = ap.parse_args()
    rows = []
    for f in range(5):
        p = Path(f"{args.prefix}{f}.pt.preds.json")
        if not p.exists():
            print(f"[warn] missing {p}"); continue
        d = json.loads(p.read_text(encoding="utf-8"))
        for r in d["test"]:
            r["fold"] = f; rows.append(r)
    n = len(rows); R = len(rows[0]["probs"])
    gold = np.array([r["gold"] for r in rows])
    P = np.array([r["probs"] for r in rows])
    print(f"== latent_thought CV5 OOF n={n} R={R} ==")
    out = {"n": n}
    for r in range(R):
        acc = float((P[:, r].argmax(1) == gold).mean())
        out[f"round{r+1}"] = {"acc": acc}
        print(f"  round {r+1}: acc {100*acc:.2f}%")
    ens = P.mean(1).argmax(1)
    a = float((ens == gold).mean())
    out["ens"] = {"acc": a}
    print(f"  ens: acc {100*a:.2f}%")
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] -> {args.out}")

if __name__ == "__main__":
    main()
