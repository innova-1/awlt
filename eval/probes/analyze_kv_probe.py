"""汇总 SALMONN KV 注入探针结果：direct 读出 vs 链末读出。"""
from __future__ import annotations

import json
import sys
from math import comb
from pathlib import Path


def mcnemar_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def main():
    rows = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    rows = [r for r in rows if r.get("gold", -1) >= 0 and r.get("p_chain")]
    n = len(rows)
    da = sum(r["pred_direct"] == r["gold"] for r in rows) / n
    ca = sum(r["pred_chain"] == r["gold"] for r in rows) / n
    fixed = sum(r["pred_direct"] != r["gold"] and r["pred_chain"] == r["gold"] for r in rows)
    broke = sum(r["pred_direct"] == r["gold"] and r["pred_chain"] != r["gold"] for r in rows)
    changed = sum(r["pred_direct"] != r["pred_chain"] for r in rows)
    trunc = sum(1 for r in rows if r.get("chain_len", 0) >= 1024)
    avg_len = sum(r.get("chain_len", 0) for r in rows) / n
    # confidence / ECE 简版
    def calib(key, pred_key):
        confs = [max(r[key]) for r in rows]
        corrs = [int(r[pred_key] == r["gold"]) for r in rows]
        brier = sum((c - y) ** 2 for c, y in zip(confs, corrs)) / n
        eb = [0.0] * 10; cnt = [0] * 10
        for c, y in zip(confs, corrs):
            b = min(int(c * 10), 9); eb[b] += y; cnt[b] += 1
        ece = sum(abs(eb[b] / cnt[b] - (b + 0.5) / 10) * cnt[b] / n for b in range(10) if cnt[b])
        return sum(confs) / n, brier, ece
    dc, db, de = calib("p_direct", "pred_direct")
    cc, cb, ce = calib("p_chain", "pred_chain")
    print(f"n={n}")
    print(f"direct: acc={100*da:.2f}% conf={dc:.3f} brier={db:.3f} ece={de:.3f}")
    print(f"chain : acc={100*ca:.2f}% conf={cc:.3f} brier={cb:.3f} ece={ce:.3f}")
    print(f"changed={changed} fixed={fixed} broke={broke} "
          f"p(McNemar)={mcnemar_p(broke, fixed):.4f}")
    print(f"avg chain tokens={avg_len:.0f} truncated(>=1024)={trunc}")


if __name__ == "__main__":
    main()
