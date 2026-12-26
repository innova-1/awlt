"""Verify the published task counts and, optionally, the archived MMSU predictions."""

import argparse
import csv
import hashlib
import json
from itertools import combinations
from pathlib import Path


METHODS = ("one", "mean", "MAP", "Bayes")
DIGEST = "7763be8084ef6807279779a23219843dfae5e180d6cc3121d894dc19501c18b3"


def check_table():
    with Path(__file__).with_name("mmsu_by_task.csv").open(encoding="utf-8", newline="") as f:
        table = {}
        for row in csv.DictReader(f):
            name = row.pop("task")
            assert name and name not in table
            scores = {key: int(value) for key, value in row.items()}
            assert all(0 <= scores[m] <= scores["n"] for m in METHODS)
            assert scores["rotation_net"] == scores["mean"] - scores["one"]
            assert scores["Bayes_vs_mean_net"] == scores["Bayes"] - scores["mean"]
            table[name] = scores

    total = sum(t["n"] for t in table.values())
    assert len(table) == 43 and total == 4547
    for method, expected in zip(METHODS, (3064, 3151, 3178, 3178)):
        count = sum(t[method] for t in table.values())
        assert count == expected
        print(f"{method:6s} {count}/{total}  {count / total:.2%}")
    delta = [t["Bayes"] - t["one"] for t in table.values()]
    outcome = (sum(d > 0 for d in delta), delta.count(0), sum(d < 0 for d in delta))
    assert outcome == (30, 5, 8)
    print("Task wins / ties / losses", outcome)
    return table


def check_predictions(root, table):
    import numpy as np

    raw = (root / "mmsu.jsonl").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == DIGEST, "Different prediction file"
    records = [json.loads(line) for line in raw.splitlines()]
    summary = json.loads((root / "mmsu_report.json").read_text(encoding="utf-8"))
    n = len(records)
    assert n == len({r["id"] for r in records}) == summary["n"] == 4547
    gold = np.array([r["gold"] for r in records])
    tasks, idx = np.unique([r["task"] for r in records], return_inverse=True)
    sizes = np.bincount(idx)
    assert set(tasks) == set(table)
    for name, size in zip(tasks, sizes):
        assert size == table[name]["n"]

    raw_rotations = np.array([r["d"]["tree"]["byrot"] for r in records])
    aligned = np.stack([np.roll(raw_rotations[:, j], -j, axis=1) for j in range(4)], axis=1)
    probs = {m: np.array([r["probs"][m] for r in records]) for m in records[0]["probs"]}
    probs["one"] = np.array([r["d"]["one"]["p"] for r in records])
    assert np.allclose(aligned.mean(axis=1), probs["mean"], atol=1e-6)
    pred = {m: p.argmax(axis=1) for m, p in probs.items()}
    correct = {m: (a == gold).astype(int) for m, a in pred.items()}
    assert np.array_equal(pred["MAP"], pred["Bayes"])
    for m in ("group", "hier"):
        assert np.array_equal(pred[m], pred["mean"])

    for m, p in probs.items():
        assert p.shape == (n, 4) and np.all(p >= 0) and np.allclose(p.sum(axis=1), 1)
        hits = correct[m]
        if m in METHODS:
            expected = [table[t][m] for t in tasks]
            assert np.array_equal(np.bincount(idx, weights=hits), expected)
        confidence = p.max(axis=1)
        bins = np.minimum((10 * confidence).astype(int), 9)
        ece = np.abs(np.bincount(bins, weights=confidence - hits)).sum() / n
        nll = -np.log(p[np.arange(n), gold].clip(1e-30)).mean()
        ref = summary["stats"][m]
        assert hits.sum() == ref["correct"]
        assert np.allclose([ece, nll], [ref["ece"], ref["nll"]])
        print(f"{m:6s} accuracy {hits.mean():.2%}  ECE {ece:.2%}  NLL {nll:.4f}")

    # Reuse the same draws of whole tasks across all paired comparisons.
    rng = np.random.default_rng(2601)
    k = len(tasks)
    w = rng.multinomial(k, np.full(k, 1 / k), size=20000)
    comparisons = [("one", "mean"), ("mean", "MAP"), ("mean", "Bayes"),
                   ("MAP", "Bayes"), ("one", "Bayes")]
    for before, after in comparisons:
        d = correct[after] - correct[before]
        # Drawing counts of -1, 0 and +1 is equivalent to resampling paired questions.
        counts = rng.multinomial(n, np.bincount(d + 1, minlength=3) / n, size=20000)
        ci = np.quantile(100 * (counts[:, 2] - counts[:, 0]) / n, [.025, .975])
        task_delta = np.bincount(idx, weights=d)
        task_ci = np.quantile(100 * (w @ task_delta) / (w @ sizes), [.025, .975])
        print(before, "->", after, "wins/losses", (d > 0).sum(), (d < 0).sum(),
              "question / task intervals (pp)", ci.round(2), task_ci.round(2))
        print("Net by correct letter", np.bincount(gold, weights=d).astype(int))

    votes = aligned.argmax(axis=2)
    agree = np.all(votes == votes[:, :1], axis=1)
    for group, mask in (("agree", agree), ("disagree", ~agree)):
        print(group, mask.sum(), {m: int(correct[m][mask].sum()) for m in METHODS})
    print("Branch 0 vs single mismatches", (votes[:, 0] != pred["one"]).sum())
    print("Branch 0 correct", (votes[:, 0] == gold).sum())
    for pair in combinations(range(4), 2):
        answer = aligned[:, list(pair)].mean(axis=1).argmax(axis=1)
        print("Two-order replay", pair, (answer == gold).sum())
    for mode in ("one", "tree", "post"):
        t = np.array([r["post_ms"] if mode == "post" else r["d"][mode]["ms"] for r in records])
        timing = np.array([t.mean(), *np.percentile(t, [50, 95])])
        assert np.allclose(timing, summary["time_ms"][mode])
        print(mode, "mean / median / P95 (ms)", timing.round(2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, help="directory with mmsu.jsonl and mmsu_report.json")
    args = parser.parse_args()
    counts = check_table()
    if args.root is not None:
        check_predictions(args.root, counts)
