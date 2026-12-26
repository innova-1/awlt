"""Recompute matched Review Token controls from the saved MMSU predictions.

Run with Python 3 and the shared review-check directory as the sole argument.
The query and backbone audio stay fixed. Only the extra branch receives donor K/V.
"""
import json
import math
import sys
from pathlib import Path
from statistics import mean


def load_groups(root):
    pairs = json.loads((root / "pairs.json").read_text(encoding="utf-8"))
    with (root / "audio" / "groups.jsonl").open(encoding="utf-8") as handle:
        groups = [json.loads(line) for line in handle]
    assert len(groups) == len(pairs) == 2491
    seen = set()
    for items, meta in zip(groups, pairs):
        assert 2 <= len(items) == len(meta) <= 3
        assert [x["id"] for x in items] == [x["id"] for x in meta]
        assert len({x["sha256"] for x in meta}) == len(meta)
        for row, donor in zip(items, items[1:] + items[:1]):
            assert row["id"] not in seen and row["donor"] == donor["id"]
            seen.add(row["id"])
            assert row["task"] == donor["task"]
            assert len(row["indices"]) == len(donor["indices"])
            assert row["gold"] in row["indices"]
            for mode in ("off", "original", "swap"):
                probs = row[mode]["p"]
                assert all(0 <= x <= 1 for x in probs) and abs(sum(probs) - 1) < 1e-5
                assert row[mode]["pred"] == probs.index(max(probs))
                assert row[mode]["pred"] in row["indices"]
    assert len(seen) == 5000
    return groups


def hit(row, mode):
    return int(row[mode]["pred"] == row["gold"])


def contrast(groups, first, second):
    rows = [row for block in groups for row in block]
    n = len(rows)
    diffs = [[hit(r, second) - hit(r, first) for r in block] for block in groups]
    change = sum(map(sum, diffs)) / n
    # Cluster by donor group, since items in a group share swapped evidence.
    variance = sum((sum(d) - len(d) * change) ** 2 for d in diffs)
    se = math.sqrt(variance * len(groups) / (len(groups) - 1)) / n
    tv = mean(sum(abs(x - y) for x, y in zip(r[first]["p"], r[second]["p"])) / 2
              for r in rows)
    return dict(n=n, before=sum(hit(r, first) for r in rows),
                after=sum(hit(r, second) for r in rows),
                changed=sum(r[first]["pred"] != r[second]["pred"] for r in rows),
                fixed=sum(d.count(1) for d in diffs), hurt=sum(d.count(-1) for d in diffs),
                delta_pp=round(100 * change, 3),
                ci95_pp=[round(100 * (change + z * se), 3) for z in (-1.96, 1.96)],
                mean_total_variation=round(tv, 6))


def main(root):
    groups = load_groups(root)
    for a, b in (("off", "original"), ("off", "swap"), ("swap", "original")):
        print(a, "->", b, contrast(groups, a, b))
    equal = [g for g in groups if len({r["audio_len"] for r in g}) == 1]
    print("equal length swap -> original", contrast(equal, "swap", "original"))
    for label, delta in (("fixed", 1), ("hurt", -1)):
        items = [r for g in groups for r in g if hit(r, "original") - hit(r, "off") == delta]
        print(label, len(items), "same prediction after swap",
              sum(r["swap"]["pred"] == r["original"]["pred"] for r in items),
              "same correctness after swap",
              sum(hit(r, "swap") == hit(r, "original") for r in items))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
