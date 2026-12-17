"""阶段 0 探针：测试时循环最后 k 层 R 次，对首 token 读出的影响（零训练）。

做法：把 Qwen3-8B 的 decoder layers 换成
    layers[:L-k] + layers[L-k:] * R
即最后 k 层重复施加 R 次（权重共享），其余一切不变（同一题面、同一读出、
同一 position_ids / attention mask）。不训练任何参数。

Qwen3Model.forward 是 `for decoder_layer in self.layers[: config.num_hidden_layers]`，
所以替换 ModuleList + 临时改 config.num_hidden_layers 即可复用原生 forward。

用法：
  CUDA_VISIBLE_DEVICES=5 python eval/probes/probe_loop.py \
    --model-path /ssd/yanjc/models/SALMONN-2-8B \
    --n 200 --ks 1 2 4 --rs 1 2 4 --out /ssd/yanjc/results/probe_loop.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adapters import build_adapter  # noqa: E402
from mmar_data import load_mmar  # noqa: E402
from readout import build_readout_prompt, resolve_label_ids  # noqa: E402

DEFAULT_META = "/ssd/yanjc/Data/audio/mmar/meta/MMAR-meta.json"
DEFAULT_AUDIO_ROOT = "/ssd/yanjc/Data/audio/mmar/extract"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", required=True)
    p.add_argument("--meta", default=DEFAULT_META)
    p.add_argument("--audio-root", default=DEFAULT_AUDIO_ROOT)
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ks", type=int, nargs="+", default=[1, 2, 4])
    p.add_argument("--rs", type=int, nargs="+", default=[1, 2, 4])
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bfloat16")
    return p.parse_args()


def gold_index(s) -> int | None:
    a = s.answer.strip()
    for i, c in enumerate(s.choices):
        if c.strip() == a:
            return i
    return None


@contextmanager
def loop_last_layers(llm, k: int, r: int):
    """把 Qwen3 的最后 k 层重复 r 次，退出时还原。"""
    import torch
    m = llm.model                      # Qwen3Model
    orig = m.layers
    orig_n = m.config.num_hidden_layers
    L = len(orig)
    k = min(k, L)
    new = list(orig[: L - k]) + list(orig[L - k:]) * r
    m.layers = torch.nn.ModuleList(new)
    m.config.num_hidden_layers = len(new)
    try:
        yield
    finally:
        m.layers = orig
        m.config.num_hidden_layers = orig_n


def ece(probs, golds, n_bins: int = 10) -> float:
    import numpy as np
    P = np.asarray(probs, dtype=float)
    Y = np.asarray(golds)
    conf = P.max(1)
    corr = (P.argmax(1) == Y).astype(float)
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    e = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            e += m.mean() * abs(conf[m].mean() - corr[m].mean())
    return float(100 * e)


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)

    samples = load_mmar(args.meta, args.audio_root)
    four = [s for s in samples if len(s.choices) == 4 and gold_index(s) is not None]
    rng.shuffle(four)
    chosen = four[: args.n]
    golds = [gold_index(s) for s in chosen]
    print(f"[data] 四选一 {len(four)} 题，取 {len(chosen)} 题（seed={args.seed}）")

    adapter = build_adapter("salmonn2", args.model_path, args.device, args.dtype)
    label_ids = resolve_label_ids(adapter.processor.tokenizer, 4, alphabet="abcd")

    llm = adapter.model.base_llm
    L = len(llm.model.layers)
    print(f"[model] Qwen3 layers = {L}")

    results = []
    for k in args.ks:
        for r in args.rs:
            if r == 1:
                # R=1 与 k 无关，只跑一次
                if k != args.ks[0]:
                    continue
            t0 = time.time()
            probs_all = []
            with loop_last_layers(llm, k, r):
                for s in chosen:
                    prompt = build_readout_prompt(s.question, s.choices)
                    probs = adapter.forward_logits(s.audio, prompt, label_ids,
                                                   use_cache=False)
                    probs_all.append(probs)
            P = [list(map(float, p)) for p in probs_all]
            acc = sum(1 for p, g in zip(P, golds) if max(range(4), key=lambda i: p[i]) == g) / len(P)
            mean_conf = sum(max(p) for p in P) / len(P)
            e = ece(P, golds)
            # 按置信度分桶的准确率
            order = sorted(range(len(P)), key=lambda i: max(P[i]))
            n3 = len(P) // 3
            buckets = {}
            for name, idxs in (("low", order[:n3]), ("mid", order[n3:2*n3]), ("high", order[2*n3:])):
                buckets[name] = sum(
                    1 for i in idxs if max(range(4), key=lambda j: P[i][j]) == golds[i]
                ) / max(1, len(idxs))
            rec = {
                "k": k, "r": r, "n": len(P),
                "acc": round(100 * acc, 2),
                "ece": round(e, 2),
                "mean_conf": round(100 * mean_conf, 2),
                "bucket_acc": {kk: round(100 * v, 2) for kk, v in buckets.items()},
                "seconds": round(time.time() - t0, 1),
            }
            print(json.dumps(rec, ensure_ascii=False), flush=True)
            results.append(rec)
            # 落盘（多次运行累积）
            out = Path(args.out)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"[done] -> {args.out}")


if __name__ == "__main__":
    main()
