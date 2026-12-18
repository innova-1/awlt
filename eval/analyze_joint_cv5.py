"""合并 5 折联合训练（loop_joint.py）结果并做 OOF 评估。

输入：joint_cv5_f{0..4}.pt.preds.json（每折测试集的 probs[R][4] 与置信头 c[R]）
输出：
  · 每个 R 的准确率 / 平均置信 / ECE；
  · ens4（4 步平均）准确率；
  · 置信头 c_t 的 AUROC（对"第 t 步答对"）与校准；
  · 路由：c_t >= θ 时停，输出 p_t 或 已见步平均 p；嵌套（阈值在其它 4 折上选，
    在留出折上评）的准确率与平均步数；
  · 与 loop_distill 5 折基线对照（61.08 R1 / 62.56 ens4）。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
from analyze_loop_routing import auroc, ece as ece_fn  # noqa: E402
sys.path.insert(0, str(ROOT / "train"))
from loop_distill import make_test_groups  # noqa: E402
from mmar_data import load_mmar  # noqa: E402
from anchor_distill import gold_index, video_id  # noqa: E402

META = "/ssd/yanjc/Data/audio/mmar/meta/MMAR-meta.json"
AUDIO_ROOT = "/ssd/yanjc/Data/audio/mmar/extract"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="/ssd/yanjc/results/anchor/joint_cv5_f")
    ap.add_argument("--out", default="/ssd/yanjc/results/anchor/joint_cv5_oof.json")
    args = ap.parse_args()

    # fold 分配
    samples = [s for s in load_mmar(META, AUDIO_ROOT) if len(s.choices) == 4]
    samples = [s for s in samples if gold_index(s) is not None]
    id2fold = {}
    for f in range(5):
        tg = make_test_groups(samples, 0, 0.2, 5, f)
        for s in samples:
            if video_id(s.id) in tg:
                id2fold[s.id] = f

    rows = []
    for f in range(5):
        p = Path(f"{args.prefix}{f}.pt.preds.json")
        if not p.exists():
            print(f"[warn] missing {p}")
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        for r in d["test"]:
            r["fold"] = f
            rows.append(r)
    n = len(rows)
    Rs = len(rows[0]["probs"])
    gold = np.array([r["gold"] for r in rows])
    P = np.array([r["probs"] for r in rows])  # [n, R, 4]
    C = np.array([r["c"] for r in rows])      # [n, R]
    fold = np.array([r["fold"] for r in rows])
    print(f"== joint CV5 OOF n={n} R={Rs} ==")

    out = {"n": n}
    for t in range(Rs):
        pred = P[:, t].argmax(1)
        acc = float((pred == gold).mean())
        conf = P[:, t].max(1)
        e = ece_fn(conf.tolist(), (pred == gold).tolist())
        out[f"R{t+1}"] = {"acc": acc, "conf": float(conf.mean()), "ece": e}
        print(f"  R={t+1}: acc {100*acc:.2f}%  conf {100*conf.mean():.1f}%  ECE {100*e:.2f}%")
    ens4 = P.mean(1).argmax(1)
    acc_ens = float((ens4 == gold).mean())
    out["ens4"] = {"acc": acc_ens}
    print(f"  ens4: acc {100*acc_ens:.2f}%")

    # 置信头 c_t 的 AUROC / 校准
    for t in range(Rs):
        corr_t = (P[:, t].argmax(1) == gold)
        a = auroc(C[:, t].tolist(), corr_t.tolist())
        e = ece_fn(C[:, t].tolist(), corr_t.tolist())
        out[f"c{t+1}"] = {"auroc": a, "ece": e}
        print(f"  c_{t+1}: AUROC(答对) {a:.3f}  ECE {100*e:.2f}%")
    # 用 c_1 预测 ens4 是否能救 R1（离线参考）
    helps = (~(P[:, 0].argmax(1) == gold) & (ens4 == gold))
    if helps.sum() > 0:
        print(f"  ens4 救 R1 的题: {int(helps.sum())}，c_1 AUROC={auroc(C[:,0].tolist(), helps.tolist()):.3f}")

    # 路由曲线（全量，偏乐观）
    for mode in ["stop_p", "stop_avg"]:
        best = None
        for th in [i / 20 for i in range(1, 20)]:
            pred, steps = [], []
            for i in range(n):
                st = Rs - 1
                for t in range(Rs):
                    if C[i, t] >= th:
                        st = t; break
                if mode == "stop_p":
                    pr = P[i, st]
                else:
                    pr = P[i, :st + 1].mean(0)
                pred.append(pr.argmax()); steps.append(st + 1)
            a = float(np.mean(np.array(pred) == gold))
            if best is None or a > best[0]:
                best = (a, th, float(np.mean(steps)))
        print(f"  路由[{mode}] 最优 θ={best[1]:.2f} acc {100*best[0]:.2f}% steps {best[2]:.2f}")

    # 嵌套：阈值在其它折上选，在留出折上评（stop_avg）
    for mode in ["stop_avg", "stop_p"]:
        oof_pred = np.zeros(n, dtype=int)
        oof_steps = np.zeros(n)
        for f in range(5):
            te = np.where(fold == f)[0]
            tr = np.where(fold != f)[0]
            best = None
            for th in [i / 100 for i in range(1, 100)]:
                pred, steps = [], []
                for i in tr:
                    st = Rs - 1
                    for t in range(Rs):
                        if C[i, t] >= th:
                            st = t; break
                    pr = P[i, st] if mode == "stop_p" else P[i, :st + 1].mean(0)
                    pred.append(pr.argmax()); steps.append(st + 1)
                a = float(np.mean(np.array(pred) == gold[tr]))
                if best is None or a > best[0]:
                    best = (a, th)
            th = best[1]
            for i in te:
                st = Rs - 1
                for t in range(Rs):
                    if C[i, t] >= th:
                        st = t; break
                pr = P[i, st] if mode == "stop_p" else P[i, :st + 1].mean(0)
                oof_pred[i] = pr.argmax(); oof_steps[i] = st + 1
        a = float((oof_pred == gold).mean())
        out[f"nested_{mode}"] = {"acc": a, "avg_steps": float(oof_steps.mean())}
        print(f"  嵌套路由[{mode}]: acc {100*a:.2f}%  avg_steps {float(oof_steps.mean()):.2f}")

    out["compare"] = {"loop_distill_R1": 0.6108, "loop_distill_ens4": 0.6256}
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] -> {args.out}")


if __name__ == "__main__":
    main()
