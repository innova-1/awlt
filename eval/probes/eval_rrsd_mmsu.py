"""在 MMSU（域外）上对比 Qwen3-Omni RRSD 学生（LoRA 检查点）与 base 直接读出。

题面严格用论文 F.1 模板（与 train/rrsd_paper_qwen3omni.py 完全一致），
读出方式同该脚本：最后一个 prompt token 处的 A–D 标签 logits。

用法：
  CUDA_VISIBLE_DEVICES=1,2,3 python eval/probes/eval_rrsd_mmsu.py \
      --lora /home/yanjc/awlt_results/rrsd_paper_qwen3omni_e3.pt \
      --out /home/yanjc/awlt_results/rrsd_mmsu
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from dataclasses import dataclass
from math import comb
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "eval" / "probes"))
sys.path.insert(0, str(ROOT / "train"))

from gen_mmar_qwen3omni import load_wav_16k  # noqa: E402
from paper_template import LETTERS  # noqa: E402
import rrsd_paper_qwen3omni as R  # noqa: E402

MANIFEST = "/ssd/yanjc/Data/audio/mmsu/manifest.jsonl"


@dataclass
class Sample:
    id: str
    audio: str
    question: str
    choices: list
    answer: str
    task: str
    gold: int


def load_mmsu(path=MANIFEST):
    out = []
    for line in Path(path).open(encoding="utf-8"):
        r = json.loads(line)
        gold = None
        a = (r.get("answer") or "").strip()
        for i, c in enumerate(r["choices"]):
            if c is not None and c.strip() == a:
                gold = i
                break
        if gold is None or not Path(r["audio"]).exists():
            continue
        out.append(Sample(r["id"], r["audio"], r["question"], r["choices"], r["answer"],
                          r.get("task", ""), gold))
    return out


def build_cache(args, samples):
    from transformers import Qwen3OmniMoeProcessor
    proc = Qwen3OmniMoeProcessor.from_pretrained(args.model_path)
    cache = {}
    t0 = time.time()
    for i, s in enumerate(samples, 1):
        inp = proc(text=R.student_text(s), audio=[load_wav_16k(s.audio)],
                   return_tensors="pt", padding=True)
        cache[s.id] = {
            "input_ids": inp["input_ids"].squeeze(0),
            "attention_mask": inp["attention_mask"].squeeze(0),
            "input_features": inp["input_features"].squeeze(0).to(torch.bfloat16),
            "feature_attention_mask": inp["feature_attention_mask"].squeeze(0),
        }
        if i % 200 == 0:
            print(f"[cache] {i}/{len(samples)} {time.time()-t0:.1f}s", flush=True)
    torch.save(cache, args.cache)
    print(f"[cache] saved {len(cache)} -> {args.cache}", flush=True)


def ece_brier(preds, probs, golds):
    n = len(golds)
    confs = []
    corrs = []
    for p, g in zip(probs, golds):
        confs.append(max(p)); corrs.append(int(max(range(len(p)), key=lambda i: p[i]) == g))
    acc = sum(corrs) / n
    conf = sum(confs) / n
    brier = sum((c - y) ** 2 for c, y in zip(confs, corrs)) / n
    eb = [0.0] * 10; cnt = [0] * 10
    for c, y in zip(confs, corrs):
        b = min(int(c * 10), 9); eb[b] += y; cnt[b] += 1
    ece = sum(abs(eb[b] / cnt[b] - (b + 0.5) / 10) * cnt[b] / n for b in range(10) if cnt[b])
    return {"acc": round(100 * acc, 2), "conf": round(conf, 4),
            "brier": round(brier, 4), "ece": round(ece, 4), "n": n}, corrs


def mcnemar_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def eval_split(model, cache, samples, device, dtype, batch_size):
    out = {}
    with torch.no_grad():
        for b0 in range(0, len(samples), batch_size):
            chunk = samples[b0:b0 + batch_size]
            ids = [s.id for s in chunk]
            n_lab = [len(s.choices) for s in chunk]
            lp, _ = R.forward_label_logprobs(model, cache, ids, n_lab, device, dtype)
            pr = lp.exp().float().cpu()
            for s, p in zip(chunk, pr):
                n = len(s.choices)
                q = p[:n] / p[:n].sum()
                out[s.id] = q.tolist()
            if (b0 // batch_size) % 50 == 0:
                print(f"[eval] {b0 + len(chunk)}/{len(samples)}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default=R.DEFAULT_MODEL)
    ap.add_argument("--lora", default="/home/yanjc/awlt_results/rrsd_paper_qwen3omni_e3.pt")
    ap.add_argument("--cache", default="/home/yanjc/awlt_results/mmsu_qwen3omni_cache.pt")
    ap.add_argument("--out", default="/home/yanjc/awlt_results/rrsd_mmsu")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-memory-gb", type=float, default=44.0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    samples = load_mmsu()
    if args.limit:
        samples = samples[:args.limit]
    print(f"[data] {len(samples)} 题", flush=True)
    if not Path(args.cache).exists():
        build_cache(args, samples)
    cache = torch.load(args.cache, map_location="cpu")

    from transformers import Qwen3OmniMoeConfig, Qwen3OmniMoeThinkerForConditionalGeneration
    t0 = time.time()
    cfg = Qwen3OmniMoeConfig.from_pretrained(args.model_path).thinker_config
    kw = dict(config=cfg, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="auto")
    if args.max_memory_gb:
        n_gpu = torch.cuda.device_count()
        kw["max_memory"] = {i: f"{args.max_memory_gb}GiB" for i in range(n_gpu)}
        kw["max_memory"]["cpu"] = "64GiB"
    model = Qwen3OmniMoeThinkerForConditionalGeneration.from_pretrained(args.model_path, **kw)
    model.eval()
    device = model.get_input_embeddings().weight.device
    dtype = torch.bfloat16
    print(f"[model] loaded in {time.time()-t0:.1f}s", flush=True)

    # LoRA 结构先挂上（lora_B 初始为 0 == base），base 评测即等价于原模型
    import re
    pat = re.compile(r"model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)$")
    modules = dict(model.named_modules())
    targets = [(n, m) for n, m in modules.items() if pat.search(n) and isinstance(m, torch.nn.Linear)]
    r = 64
    if Path(args.lora).exists():
        ck = torch.load(args.lora, map_location="cpu")
        r = ck.get("args", {}).get("lora_r", 64)
    for name, mod in targets:
        parent_name, attr = name.rsplit(".", 1)
        setattr(modules[parent_name], attr, R.LoRALinear(mod, r, 2 * r, 0.0))
    print(f"[lora] attached {len(targets)} linears r={r}", flush=True)

    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    res = {}
    res["base"] = eval_split(model, cache, samples, device, dtype, args.batch_size)

    if Path(args.lora).exists():
        ck = torch.load(args.lora, map_location="cpu")
        sd = ck.get("lora", ck)
        miss = model.load_state_dict(sd, strict=False)
        print(f"[load-lora] missing={len(miss.missing_keys)} unexpected={len(miss.unexpected_keys)}",
              flush=True)
        res["sft"] = eval_split(model, cache, samples, device, dtype, args.batch_size)
    else:
        print(f"[warn] lora not found: {args.lora}", flush=True)

    rows = []
    for s in samples:
        row = {"id": s.id, "task": s.task, "gold": s.gold, "answer": s.answer,
               "choices": s.choices}
        for k, d in res.items():
            p = d[s.id]; pred = max(range(len(p)), key=lambda i: p[i])
            row[k] = {"probs": p, "pred": pred, "correct": int(pred == s.gold)}
        rows.append(row)
    (out_dir / "rows.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")

    # 汇总
    summary = {}
    for k in res:
        m, _ = ece_brier(None, [r[k]["probs"] for r in rows], [r["gold"] for r in rows])
        summary[k] = m
        print(f"[{k}] {m}", flush=True)
    if "sft" in res:
        b = sum(1 for r in rows if r["base"]["correct"] and not r["sft"]["correct"])
        c = sum(1 for r in rows if r["sft"]["correct"] and not r["base"]["correct"])
        summary["paired"] = {"base_only": b, "sft_only": c, "mcnemar_p": round(mcnemar_p(b, c), 4)}
        print(f"[paired] base-only {b}, sft-only {c}, p={mcnemar_p(b, c):.4f}", flush=True)
    # 分 task
    tasks = sorted({r["task"] for r in rows})
    by_task = {}
    for t in tasks:
        sub = [r for r in rows if r["task"] == t]
        by_task[t] = {k: round(100 * sum(r[k]["correct"] for r in sub) / len(sub), 2) for k in res}
        by_task[t]["n"] = len(sub)
    summary["by_task"] = by_task
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                          encoding="utf-8")
    print("[done]", flush=True)


if __name__ == "__main__":
    main()
