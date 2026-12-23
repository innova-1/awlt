"""Qwen3-14B 文本教师：用 Qwen3-8B+SALMONN KV 链生成的音频描述作为上下文做 4 选 1 读出/生成。

背景：SALMONN KV 直接注入 Qwen3-14B 不可行（KV 空间不兼容，direct 32% ≈ 随机）。
改走两阶段：SALMONN KV → Qwen3-8B 链（音频描述+推理）→ Qwen3-14B（文本）重新推理得答案。

用法：
  CUDA_VISIBLE_DEVICES=5 python eval/probes/qwen14_text_from_chain.py --limit 50 \
      --out /home/yanjc/awlt_results/kv_mmar/direct_rows_qwen14_chain.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "eval" / "probes"))

from mmar_data import load_mmar  # noqa: E402
from kv_inject_salmonn import LETTERS, opt_body  # noqa: E402

META = "/ssd/yanjc/Data/audio/mmar/meta/MMAR-meta.json"
AUDIO_ROOT = "/ssd/yanjc/Data/audio/mmar/extract"
_ANS_RE = re.compile(r"(?is)\n\s*\**\s*(?:final\s+)?answer\s*\**\s*[:\-]\s*.*$")
_OPT_LINE_RE = re.compile(r"^\**\s*\(?[A-J]\)?[\.\):]?\s")


def strip_answer(chain: str) -> str:
    t = chain.replace("<think>", "").replace("</think>", "").strip()
    m = _ANS_RE.search(t)
    if m:
        t = t[:m.start()].strip()
    else:
        paras = [p.strip() for p in re.split(r"\n\s*\n", t) if p.strip()]
        if paras and _OPT_LINE_RE.match(paras[-1]) and len(paras[-1]) < 140:
            t = "\n\n".join(paras[:-1])
    return t


_ANS_LET = re.compile(r"(?is)(?:final\s+)?answer\s*\**\s*[:\-]?\s*\**\s*\(?([A-J])\)?")
_PAREN_LET = re.compile(r"\(([A-J])\)")


def parse_letter_robust(text, letters):
    t = text or ""
    ms = [m.group(1) for m in _ANS_LET.finditer(t) if m.group(1) in letters]
    if not ms:
        ms = [m.group(1) for m in _PAREN_LET.finditer(t[-300:]) if m.group(1) in letters]
    if not ms:
        return 0, None
    letter = ms[-1]
    return letters.index(letter), letter


def prompt_from_desc(question, choices, desc, use_chain_reasoning=False):
    opts = "\n".join(f"({LETTERS[i]}) {c}" for i, c in enumerate(choices))
    ctx = ("Audio description and analysis:\n" + desc) if use_chain_reasoning else ("Audio description:\n" + desc)
    return (f"{ctx}\n\nQuestion: {question}\nOptions:\n{opts}\n"
            "The correct answer is (")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qwen", default="/ssd/common/LLMs/Qwen3-14B")
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--use-full-chain", action="store_true")
    ap.add_argument("--think", action="store_true",
                    help="enable_thinking=True，贪心生成推理链后按 normalize 判字母")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--out", default="/home/yanjc/awlt_results/kv_mmar/direct_rows_qwen14_chain.json")
    ap.add_argument("--rows", default="/home/yanjc/awlt_results/kv_mmar/kv_rows.json")
    ap.add_argument("--chains", default="/home/yanjc/awlt_results/kv_mmar/chain_rows.json")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    samples = [s for s in load_mmar(META, AUDIO_ROOT) if len(s.choices) == 4]
    rows = json.loads(Path(args.rows).read_text())
    chains = json.loads(Path(args.chains).read_text())
    use = [s for s in samples if s.id in rows and rows[s.id].get("gold", -1) >= 0
           and s.id in chains][:args.limit]
    print(f"[data] {len(use)} 题", flush=True)

    tok = AutoTokenizer.from_pretrained(args.qwen)
    qwen = AutoModelForCausalLM.from_pretrained(
        args.qwen, torch_dtype=torch.bfloat16, device_map=args.device).eval()
    lab_all = [tok.encode(c, add_special_tokens=False)[0] for c in LETTERS[:6]]

    out_path = Path(args.out)
    done = json.loads(out_path.read_text()) if out_path.exists() else {}
    t0 = time.time()
    correct = 0; n_done = 0
    if args.think:
        from normalize import normalize
    for i, s in enumerate(use, 1):
        if s.id in done:
            continue
        desc = strip_answer(chains[s.id]["chain"])
        n = len(s.choices)
        gold = rows[s.id]["gold"]
        if args.think:
            opts = "\n".join(f"({LETTERS[k]}) {c}" for k, c in enumerate(s.choices))
            body = (f"Audio description and analysis:\n{desc}\n\nQuestion: {s.question}\n"
                    f"Options:\n{opts}\nThink step by step, then end with a line exactly: "
                    "Answer: (X)")
            rendered = tok.apply_chat_template(
                [{"role": "user", "content": body}], tokenize=False,
                add_generation_prompt=True, enable_thinking=True)
            ids = tok(rendered, return_tensors="pt", add_special_tokens=False)["input_ids"].to(args.device)
            with torch.inference_mode():
                gen = qwen.generate(ids, attention_mask=torch.ones_like(ids),
                                    max_new_tokens=args.max_new_tokens, do_sample=False,
                                    pad_token_id=tok.eos_token_id)
            text = tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=True)
            pred, letter = parse_letter_robust(text, LETTERS[:len(s.choices)])
            done[s.id] = {"gold": gold, "pred": pred, "letter": letter,
                          "trunc": not bool(letter), "text": text[-3000:]}
        else:
            body = prompt_from_desc(s.question, s.choices, desc, args.use_full_chain)
            rendered = tok.apply_chat_template(
                [{"role": "user", "content": body}], tokenize=False,
                add_generation_prompt=True, enable_thinking=False)
            ids = tok(rendered, return_tensors="pt", add_special_tokens=False)["input_ids"].to(args.device)
            with torch.inference_mode():
                o = qwen(input_ids=ids)
            p = torch.softmax(o.logits[0, -1, lab_all[:n]].float(), 0).cpu().tolist()
            pred = max(range(n), key=lambda k: p[k])
            done[s.id] = {"p": p, "gold": gold, "pred": pred}
        n_done += 1; correct += int(pred == gold)
        if i % 5 == 0:
            out_path.write_text(json.dumps(done, ensure_ascii=False), encoding="utf-8")
            print(f"[eval {i}/{len(use)}] acc {100*correct/max(1,n_done):.1f}% {time.time()-t0:.0f}s",
                  flush=True)
    out_path.write_text(json.dumps(done, ensure_ascii=False), encoding="utf-8")
    print(f"[done] acc {100*correct/max(1,n_done):.2f}%  n={n_done}", flush=True)


if __name__ == "__main__":
    main()
