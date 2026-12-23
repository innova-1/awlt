"""SII-Decision-4B 的 MMAR text-only 基线（无音频输入）。

按官方 sii_decision/infer.py 的接口复刻：
  prompt = chat_template(user: State/Question/Options, thinking disabled) + "The correct answer is ("
  一个前向，取最后有效位置的 hidden，过 lm_head，只在合法选项标签 token 上 softmax。

MMAR 的音频基线里 state 置空（text-only 对照），选项 key 用 (A)(B)(C)(D)。

用法（需要 transformers 5.x 的 qwen35 环境）：
  CUDA_VISIBLE_DEVICES=0 /ssd/yanjc/envs/qwen35/bin/python eval/probes/sii_decision_text_baseline.py \
      --out /home/yanjc/awlt_results/sii4b_mmar_text.json
"""
from __future__ import annotations

import argparse
import json
import math
import string
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))

from mmar_data import load_mmar  # noqa: E402

META = "/ssd/yanjc/Data/audio/mmar/meta/MMAR-meta.json"
AUDIO_ROOT = "/ssd/yanjc/Data/audio/mmar/extract"
ANSWER_CUE = "The correct answer is ("


def option_labels(tokenizer):
    candidates = list(string.ascii_uppercase) + [
        a + b for a in string.ascii_uppercase for b in string.ascii_uppercase
    ]
    labels = [l for l in candidates if len(tokenizer.encode(l, add_special_tokens=False)) == 1][:255]
    assert len(labels) == 255, len(labels)
    return labels


def build_row(s, state=""):
    keys = [string.ascii_uppercase[i] for i in range(len(s.choices))]
    return {
        "id": s.id, "type": "choice", "state": state,
        "question": s.question,
        "options": [{"key": keys[i], "desc": c} for i, c in enumerate(s.choices)],
    }


def render_prompt(tokenizer, row, labels):
    choices = "\n".join(
        f"({labels[i]}) {o['key']}: {o['desc']}" for i, o in enumerate(row["options"]))
    body = f"State:\n{row['state']}\nQuestion: {row['question']}\nOptions:\n{choices}".rstrip()
    prefix = tokenizer.apply_chat_template(
        [{"role": "user", "content": body}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False)
    return prefix + ANSWER_CUE


def ece_calib(probs, golds):
    n = len(golds)
    confs, corrs = [], []
    for p, g in zip(probs, golds):
        confs.append(max(p)); corrs.append(int(max(range(len(p)), key=lambda i: p[i]) == g))
    acc = sum(corrs) / n; conf = sum(confs) / n
    brier = sum((c - y) ** 2 for c, y in zip(confs, corrs)) / n
    eb = [0.0] * 10; cnt = [0] * 10
    for c, y in zip(confs, corrs):
        b = min(int(c * 10), 9); eb[b] += y; cnt[b] += 1
    ece = sum(abs(eb[b] / cnt[b] - (b + 0.5) / 10) * cnt[b] / n for b in range(10) if cnt[b])
    return {"acc": round(100 * acc, 2), "conf": round(conf, 4),
            "brier": round(brier, 4), "ece": round(ece, 4), "n": n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/ssd/yanjc/models/SII-Decision-4B-LoRA")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--state", default="")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="/home/yanjc/awlt_results/sii4b_mmar_text.json")
    args = ap.parse_args()

    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    samples = load_mmar(META, AUDIO_ROOT, limit=args.limit)
    samples = [s for s in samples if 2 <= len(s.choices) <= 6]
    print(f"[data] {len(samples)} 题", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "right"
    labels = option_labels(tok)
    label_ids_all = torch.tensor([tok.encode(l, add_special_tokens=False)[0] for l in labels])
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map=args.device, attn_implementation="sdpa")
    model.eval()
    backbone = getattr(model.model, "language_model", model.model)
    head = model.get_output_embeddings()
    in_dev = model.get_input_embeddings().weight.device
    head_dev = head.weight.device
    print(f"[model] loaded; layers={model.config.text_config.num_hidden_layers}", flush=True)

    rows = [build_row(s, args.state) for s in samples]
    prompts = [render_prompt(tok, r, labels) for r in rows]
    out = []
    for b0 in range(0, len(rows), args.batch_size):
        batch_rows = rows[b0:b0 + args.batch_size]
        enc = tok(prompts[b0:b0 + args.batch_size], padding=True, return_tensors="pt",
                  add_special_tokens=False)
        lengths = enc["attention_mask"].sum(-1)
        enc = {k: v.to(in_dev) for k, v in enc.items()}
        with torch.inference_mode():
            hidden = backbone(**enc, use_cache=False, return_dict=True).last_hidden_state
            end = (lengths - 1).to(hidden.device)
            slot = hidden[torch.arange(len(batch_rows), device=hidden.device), end].to(head_dev)
            logits = head(slot).float().index_select(-1, label_ids_all.to(head_dev))
        for i, r in enumerate(batch_rows):
            n = len(r["options"])
            p = logits[i, :n].softmax(-1).cpu().tolist()
            out.append({"id": r["id"], "probs": p,
                        "pred": max(range(n), key=lambda k: p[k])})
        if b0 % (args.batch_size * 20) == 0:
            print(f"[eval] {b0 + len(batch_rows)}/{len(rows)}", flush=True)

    golds = [s.choices.index(s.answer) if s.answer in s.choices else -1 for s in samples]
    keep = [(o, g) for o, g in zip(out, golds) if g >= 0]
    m = ece_calib([o["probs"] for o, _ in keep], [g for _, g in keep])
    print("[sii4b text-only]", m, flush=True)
    Path(args.out).write_text(json.dumps({"rows": out, "metrics": m}, ensure_ascii=False),
                              encoding="utf-8")
    print("[done]", flush=True)


if __name__ == "__main__":
    main()
