"""可靠性分析：把置信度分箱，看每个箱内的实际正确率是否与置信度一致。

判据有三层：
  1. **对角线一致性**：箱内正确率应落在对角线附近（置信度 0.8 的箱，正确率也约 0.8）。
  2. **单调性**：置信度越高，箱内正确率应越高；否则置信度没有排序能力。
  3. **ECE / Brier**：偏差的总体大小。

数据来自已落盘的逐题预测（pred / gold / conf），不重新跑模型。
输出：一张 SVG 可靠性图（两个面板：MMSU 与 MMAR），以及控制台表格。

用法：
  python eval/analyze_reliability.py --out docs/figures/reliability.svg
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))

META = "/ssd/yanjc/Data/audio/mmar/meta/MMAR-meta.json"
AUDIO_ROOT = "/ssd/yanjc/Data/audio/mmar/extract"

SERIES = [("#2a78d6", "蒸馏学生"), ("#eb6834", "单次读出"), ("#1baf7a", "位置边缘化")]


def video_id(sid: str) -> str:
    p = sid.rsplit("_", 2)
    return p[0] if len(p) == 3 else sid


def heldout_ids() -> set[str]:
    from mmar_data import load_mmar
    rows = [s for s in load_mmar(META, AUDIO_ROOT) if len(s.choices) == 4]

    def gold(s):
        a = s.answer.strip()
        for i, c in enumerate(s.choices):
            if c.strip() == a:
                return i
        return None

    rows = [s for s in rows if gold(s) is not None]
    groups = sorted({video_id(s.id) for s in rows})
    random.seed(0)
    random.shuffle(groups)
    keep = set(groups[: max(1, int(len(groups) * 0.2))])
    return {s.id for s in rows if video_id(s.id) in keep}


def load_pairs() -> dict[str, list[tuple[float, bool]]]:
    """返回 {方法名: [(置信度, 是否正确), ...]}。"""
    out: dict[str, list[tuple[float, bool]]] = {}

    mmsu_stu = json.loads(Path("/tmp/mmsu_student.preds.json").read_text())
    out["MMSU·蒸馏学生"] = [(r["conf"], r["pred"] == r["gold"]) for r in mmsu_stu]

    mmsu_base = json.loads(Path("/tmp/mmsu_base2.preds.json").read_text())
    out["MMSU·单次读出"] = [(r["single_conf"], r["single"] == r["gold"]) for r in mmsu_base]
    out["MMSU·位置边缘化"] = [(r["marg_conf"], r["marg"] == r["gold"]) for r in mmsu_base]

    mmar_stu = json.loads(Path("/ssd/yanjc/results/anchor/anchor_seed1.pt.preds.json").read_text())
    out["MMAR·蒸馏学生"] = [(r["conf"], r["pred"] == r["gold"]) for r in mmar_stu]

    ids = heldout_ids()
    dump = {}
    for f in ("full_0", "full_1", "full_2"):
        for it in json.loads(Path(f"/tmp/bias/{f}.json").read_text()):
            dump[it["id"]] = it
    pairs = []
    for i in ids:
        if i in dump:
            p = dump[i]["probs"][0]
            pred = max(range(len(p)), key=lambda t: p[t])
            pairs.append((max(p), pred == dump[i]["gold_i"]))
    out["MMAR·单次读出"] = pairs
    return out


def reliability(pairs, nbins=10):
    bins = [[] for _ in range(nbins)]
    for conf, ok in pairs:
        bins[min(nbins - 1, int(conf * nbins))].append((conf, ok))
    rows = []
    for b in range(nbins):
        if not bins[b]:
            continue
        n = len(bins[b])
        rows.append({"lo": b / nbins, "hi": (b + 1) / nbins, "n": n,
                     "conf": sum(c for c, _ in bins[b]) / n,
                     "acc": sum(1 for _, y in bins[b] if y) / n})
    return rows


def ece_brier(pairs, rows):
    n = len(pairs)
    ece = sum(r["n"] / n * abs(r["conf"] - r["acc"]) for r in rows)
    brier = sum((c - (1.0 if y else 0.0)) ** 2 for c, y in pairs) / n
    return ece, brier


def spearman(xs, ys):
    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        for pos, i in enumerate(order):
            r[i] = pos + 1
        return r
    rx, ry = rank(xs), rank(ys)
    n = len(xs)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else 0.0


def path(rows, w, h, pad):
    pts = [(pad + r["conf"] * w, pad + (1 - r["acc"]) * h) for r in rows]
    return " ".join(("M" if i == 0 else "L") + f"{x:.1f},{y:.1f}" for i, (x, y) in enumerate(pts))


def panel(title, methods, rows_by, x0, y0, w, h, pad):
    svg = []
    _labels = []
    svg.append(f'<text x="{x0 + w/2:.0f}" y="{y0 - 22}" text-anchor="middle" '
               f'font-size="14" font-weight="600" fill="#0b0b0b">{title}</text>')
    # 图例：>=2 条线必须有图例，身份不能只靠颜色
    lx = x0 + 10
    for color, label, _ in methods:
        svg.append(f'<line x1="{lx}" y1="{y0-2}" x2="{lx+18}" y2="{y0-2}" '
                   f'stroke="{color}" stroke-width="2"/>')
        svg.append(f'<circle cx="{lx+9}" cy="{y0-2}" r="3.5" fill="{color}"/>')
        svg.append(f'<text x="{lx+24}" y="{y0+2}" font-size="11" fill="#52514e">{label}</text>')
        lx += 30 + 7 * len(label)
    # 网格与刻度
    for t in (0, 0.25, 0.5, 0.75, 1.0):
        gx = x0 + pad + t * w
        gy = y0 + pad + (1 - t) * h
        svg.append(f'<line x1="{gx:.1f}" y1="{y0+pad}" x2="{gx:.1f}" y2="{y0+pad+h}" '
                   f'stroke="#e8e7e3" stroke-width="1"/>')
        svg.append(f'<line x1="{x0+pad}" y1="{gy:.1f}" x2="{x0+pad+w}" y2="{gy:.1f}" '
                   f'stroke="#e8e7e3" stroke-width="1"/>')
        svg.append(f'<text x="{gx:.1f}" y="{y0+pad+h+16}" text-anchor="middle" font-size="11" '
                   f'fill="#52514e">{t:g}</text>')
        svg.append(f'<text x="{x0+pad-8}" y="{gy+4:.1f}" text-anchor="end" font-size="11" '
                   f'fill="#52514e">{t:g}</text>')
    # 对角线
    svg.append(f'<line x1="{x0+pad}" y1="{y0+pad+h}" x2="{x0+pad+w}" y2="{y0+pad}" '
               f'stroke="#b8b7b0" stroke-width="1.5" stroke-dasharray="5 4"/>')
    for color, label, key in methods:
        rows = rows_by[key]
        d = path(rows, w, h, pad)
        svg.append(f'<g transform="translate({x0},{y0})">')
        svg.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2"/>')
        for r in rows:
            cx = pad + r["conf"] * w
            cy = pad + (1 - r["acc"]) * h
            svg.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4" fill="{color}" '
                       f'stroke="#fcfcfb" stroke-width="2"/>')
        _labels.append((pad + rows[-1]["conf"] * w, pad + (1 - rows[-1]["acc"]) * h, label))
        svg.append("</g>")

    # 直接标注：先按纵坐标排序，再强制最小间距，避免互相压字
    _labels.sort(key=lambda t: t[1])
    ys = []
    for _, y, _ in _labels:
        ys.append(max(y, (ys[-1] + 14) if ys else y))
    for (x, _, label), y in zip(_labels, ys):
        svg.append(f'<text x="{x + 8:.1f}" y="{y + 4:.1f}" font-size="11" '
                   f'fill="#52514e">{label}</text>')
    svg.append(f'<text x="{x0+pad+w/2}" y="{y0+pad+h+38}" text-anchor="middle" font-size="12" '
               f'fill="#52514e">置信度</text>')
    svg.append(f'<text x="{x0-34}" y="{y0+pad+h/2}" text-anchor="middle" font-size="12" '
               f'fill="#52514e" transform="rotate(-90 {x0-34},{y0+pad+h/2})">实际正确率</text>')
    return "\n".join(svg)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/figures/reliability.svg")
    args = ap.parse_args()

    data = load_pairs()
    rows_by, summary = {}, []
    for key, pairs in data.items():
        rows = reliability(pairs)
        ece, brier = ece_brier(pairs, rows)
        rho = spearman([r["conf"] for r in rows], [r["acc"] for r in rows])
        rows_by[key] = rows
        summary.append((key, len(pairs), ece, brier, rho, rows))

    print(f"{'方法':<18}{'n':>6}{'ECE':>8}{'Brier':>8}{'分箱conf-acc相关':>18}")
    for key, n, ece, brier, rho, _ in summary:
        print(f"{key:<18}{n:>6}{100*ece:>7.2f}%{brier:>8.4f}{rho:>18.3f}")

    print("\n分箱明细（置信度区间 / 样本数 / 平均置信 / 实际正确率）")
    for key, n, ece, brier, rho, rows in summary:
        print(f"\n  {key}  (n={n})")
        for r in rows:
            print(f"    [{r['lo']:.1f},{r['hi']:.1f})  n={r['n']:>4}  "
                  f"conf={100*r['conf']:5.1f}%  acc={100*r['acc']:5.1f}%")

    mmsu = [("#2a78d6", "学生", "MMSU·蒸馏学生"),
            ("#eb6834", "单次读出", "MMSU·单次读出"),
            ("#1baf7a", "边缘化", "MMSU·位置边缘化")]
    mmar = [("#2a78d6", "学生", "MMAR·蒸馏学生"),
            ("#eb6834", "单次读出", "MMAR·单次读出")]

    p1 = panel("MMSU（n=1633）", mmsu, rows_by, 90, 80, 330, 320, 40)
    p2 = panel("MMAR 留出（n=163）", mmar, rows_by, 580, 80, 330, 320, 40)
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="960" height="500" viewBox="0 0 960 500">
<rect width="960" height="500" fill="#fcfcfb"/>
<text x="70" y="26" font-size="16" font-weight="600" fill="#0b0b0b">可靠性图：分箱置信度 vs 组内正确率</text>
<text x="70" y="44" font-size="11" fill="#52514e">虚线为完全校准（对角）；点越接近虚线，置信度越可信</text>
{p1}
{p2}
</svg>'''
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(svg, encoding="utf-8")
    print(f"\n[fig] -> {out}")


if __name__ == "__main__":
    main()
