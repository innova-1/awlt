"""Audit accuracy and selective risk on saved AWLT predictions, using only the standard library."""
import argparse
import collections
import csv
import json
import math
import statistics
import sys
from pathlib import Path

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def evaluate(path, mode, n, labels):
    rows = []
    with path.open(encoding="utf-8") as src:
        for line in src:
            x = json.loads(line)
            i = x["id"]
            assert labels.setdefault(i, x["gold"]) == x["gold"]
            y = x["steps"]["0"] if "steps" in x else (x if mode == "route" else x[mode])
            p = y["p"]
            assert abs(sum(p) - 1) < 0.01 and all(0 <= v <= 1.001 for v in p)
            rows.append((-max(p), i, int(y["pred"] != x["gold"])))
    assert len(rows) == len({t[1] for t in rows}) == len(labels) == n
    rows.sort()
    k = round(n * .90)
    kept = {i: err for _, i, err in rows[:k]}
    errors = sum(t[2] for t in rows)
    return (100 * (1 - errors / n), 100 * sum(kept.values()) / k,
            100 * (errors - sum(kept.values())) / (n - k), sum(kept.values()), kept)

def run(root, ds, writer):
    night = root.parent / "night" / "results"
    folder = root.parents[2]
    labels = {}
    n = 5000 if ds == "mmsu" else 1184
    k = round(.90 * n)
    bases = {"base":"mmsu-stage4/results/base", "answer":"coconut-stage5/results/answer1",
             "mlp":"adaptive-review/results/mlp"}
    if ds == "mmsu":
        groups = read_json(folder / "review-check/pairs.json")
        ids = {x["id"]: x["sha256"] for g in groups for x in g}
    else:
        ids = {x["id"]: x["sha256"] for x in read_json(root.parent / "pro.json")}
    models = {}
    for name in ["base", "plain", "mlp", "last", "fixed", "focus", "match"]:
        vals = []
        seeds = [500] if name == "base" else ([500,501] if name in ["focus","match"] else [500,501,502])
        for seed in seeds:
            key = ({"mlp":"mlp","plain":"answer","base":"base"}.get(name) if seed == 500 else None) or f"{name}-{seed}"
            path = folder / (bases[key] + ".jsonl") if key in bases and ds == "mmsu" else night / f"{ds}-{key}.jsonl"
            vals.append(evaluate(path, "route", n, labels))
        models[name] = vals
    for layer in [18,24,36]:
        for mode in ["off","on","route"]:
            models[f"a{layer}-{mode}"] = [
                evaluate(root / "results" / f"{ds}-a{layer}-{s}.jsonl", mode, n, labels)
                for s in [500,501]]
    assert ids.keys() == labels.keys()
    for name, vals in models.items():
        means = [statistics.mean(v[j] for v in vals) for j in range(4)]
        diffs = {}
        for i in labels:
            diffs[i] = statistics.mean(v[4].get(i, 0) for v in vals) - models["base"][0][4].get(i, 0)
        # Fixed empirical cutoffs and retained sets. Conditional, descriptive uncertainty only.
        mu = sum(diffs.values()) / n
        clusters = collections.defaultdict(float)
        for i, d in diffs.items():
            clusters[ids[i]] += d - mu
        m = len(clusters)
        delta = mu * n * 100 / k
        assert abs(delta - means[1] + models["base"][0][1]) < 1e-6
        half = 1.96 * math.sqrt(m / (m - 1) * sum(v*v for v in clusters.values())) * 100 / k
        writer.writerow([ds, name, n, m, k, len(vals), *[f"{z:.4f}" for z in (*means, delta, delta-half, delta+half)],
                         "|".join(str(v[3]) for v in vals)])

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--layers", type=Path, default=Path.cwd())
    args = parser.parse_args()
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow("dataset,method,n,recordings,kept,runs,accuracy,risk90,withheld_error,kept_errors,delta_base_pp,conditional_lo,conditional_hi,kept_errors_each".split(","))
    for dataset in ("mmsu","pro"):
        run(args.layers.resolve(), dataset, out)
