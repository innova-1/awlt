"""对 MMAR 题用 Qwen3-8B + SALMONN KV 采样多条思维链，做拒绝采样扩充正确教师链。

目标：已有贪心链（chain_rows.json）里 812 题只有 464 条"未截断且答对"；对其余 348 题
（答错或截断）每题采样 N 条（温度/top-p），用链尾 + "The correct answer is (" 读出判对错，
保留答对的链，用于 Coconut 训练数据扩充。

用法（多 shard 并行，断点续跑）：
  CUDA_VISIBLE_DEVICES=5 python eval/probes/kv_sample_chains.py --shard 0 --n-shards 4 \
      --n-samples 4 --out-dir /home/yanjc/awlt_results/kv_mmar/sampled_chains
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
from kv_inject_salmonn import LETTERS, make_cache, opt_body  # noqa: E402

META = "/ssd/yanjc/Data/audio/mmar/meta/MMAR-meta.json"
AUDIO_ROOT = "/ssd/yanjc/Data/audio/mmar/extract"
_ANS_PAT = re.compile(r"(?is)(?:final\s+)?answer\s*\**\s*[:\-]?\s*\**\s*\(?[A-J]\)?")


def sample_top_p(logits, temperature, top_p):
    logits = logits.float() / max(1e-5, temperature)
    probs = torch.softmax(logits, dim=-1)
    sp, si = torch.sort(probs, descending=True, dim=-1)
    cum = torch.cumsum(sp, dim=-1)
    mask = (cum - sp) > top_p
    sp = sp.masked_fill(mask, 0.0)
    probs = torch.zeros_like(probs).scatter_(1, si, sp)
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return torch.multinomial(probs, 1).squeeze(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qwen", default="/ssd/common/LLMs/Qwen3-8B")
    ap.add_argument("--kv-dir", default="/home/yanjc/awlt_results/kv_mmar/kv")
    ap.add_argument("--rows", default="/home/yanjc/awlt_results/kv_mmar/kv_rows.json")
    ap.add_argument("--chains", default="/home/yanjc/awlt_results/kv_mmar/chain_rows.json")
    ap.add_argument("--out-dir", default="/home/yanjc/awlt_results/kv_mmar/sampled_chains")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--n-samples", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--max-new-tokens", type=int, default=768)
    ap.add_argument("--targets", default="wrong", choices=["wrong", "all"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    torch.manual_seed(args.seed + 1000 * args.shard)
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"shard{args.shard}.jsonl"

    samples = [s for s in load_mmar(META, AUDIO_ROOT) if len(s.choices) == 4]
    rows = json.loads(Path(args.rows).read_text())
    chains = json.loads(Path(args.chains).read_text())
    samples = [s for s in samples if s.id in rows and rows[s.id].get("gold", -1) >= 0]
    if args.targets == "wrong":
        tgt = []
        for s in samples:
            r = chains.get(s.id)
            g = rows[s.id]["gold"]
            if r is None:
                tgt.append(s); continue
            p = r["p"]
            pred = max(range(len(p)), key=lambda i: p[i])
            if pred != g or r.get("truncated"):
                tgt.append(s)
        samples = tgt
    samples = samples[args.shard::args.n_shards]
    if args.limit:
        samples = samples[:args.limit]
    print(f"[data] shard {args.shard}/{args.n_shards}: {len(samples)} 题 x {args.n_samples} 采样",
          flush=True)

    done = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            try:
                r = json.loads(line); done.add((r["id"], r["sample"]))
            except Exception:
                pass
    print(f"[resume] 已有 {len(done)} 条", flush=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.qwen)
    qwen = AutoModelForCausalLM.from_pretrained(
        args.qwen, torch_dtype=torch.bfloat16, device_map=args.device).eval()
    lab_all = [tok.encode(c, add_special_tokens=False)[0] for c in LETTERS[:6]]
    eos = {tok.eos_token_id, 151645}
    embed = qwen.get_input_embeddings()
    dev = args.device
    print(f"[qwen] loaded", flush=True)

    fout = out_path.open("a", encoding="utf-8")
    t0 = time.time()
    n_new = 0
    for i, s in enumerate(samples, 1):
        todo = [j for j in range(args.n_samples) if (s.id, j) not in done]
        if not todo:
            continue
        body = opt_body(s)
        rendered = tok.apply_chat_template(
            [{"role": "user", "content": body + "Think step by step, then choose the correct option."}],
            tokenize=False, add_generation_prompt=True, enable_thinking=True)
        ids = tok(rendered, return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)
        legacy = torch.load(Path(args.kv_dir) / f"{s.id.replace('/', '_')}.pt", map_location="cpu")
        T = int(legacy[0][0].shape[2])
        N = len(todo)
        # 复制 N 份 KV + 题面，batch 采样
        cache = make_cache([(k.repeat(N, 1, 1, 1), v.repeat(N, 1, 1, 1)) for k, v in legacy], dev)
        emb = embed(ids).repeat(N, 1, 1)
        L = ids.shape[1]
        attn = torch.ones((N, T + L), dtype=torch.long, device=dev)
        pos = torch.arange(T, T + L, device=dev).unsqueeze(0).repeat(N, 1)
        with torch.inference_mode():
            o = qwen(inputs_embeds=emb, past_key_values=cache, attention_mask=attn,
                     position_ids=pos, use_cache=True)
            cur_logits = o.logits[:, -1, :]
            cur_pos = T + L
            toks = torch.empty((N, 0), dtype=torch.long, device=dev)
            finished = torch.zeros(N, dtype=torch.bool, device=dev)
            for step in range(args.max_new_tokens):
                nxt = sample_top_p(cur_logits, args.temperature, args.top_p)
                nxt = torch.where(finished, torch.full_like(nxt, tok.eos_token_id), nxt)
                toks = torch.cat([toks, nxt[:, None]], dim=1)
                finished = finished | (nxt == tok.eos_token_id)
                if step % 8 == 7:
                    for b in range(N):
                        if not finished[b] and _ANS_PAT.search(
                                tok.decode(toks[b].tolist(), skip_special_tokens=True)):
                            finished[b] = True
                if bool(finished.all()):
                    break
                e = embed(nxt[:, None])
                attn = torch.ones((N, cur_pos + 1), dtype=torch.long, device=dev)
                pos = torch.full((N, 1), cur_pos, dtype=torch.long, device=dev)
                o = qwen(inputs_embeds=e, past_key_values=cache, attention_mask=attn,
                         position_ids=pos, use_cache=True)
                cur_logits = o.logits[:, -1, :]
                cur_pos += 1
            chains_text = []
            lens = []
            for b in range(N):
                t = toks[b].tolist()
                # 去掉 eos 之后的占位
                if tok.eos_token_id in t:
                    t = t[:t.index(tok.eos_token_id)]
                chains_text.append(tok.decode(t, skip_special_tokens=True))
                lens.append(len(t))
            # 链尾读出（batch 1，逐个）
            probs = []
            for b in range(N):
                suffix_ids = tok(chains_text[b] + "\nThe correct answer is (", return_tensors="pt",
                                 add_special_tokens=False)["input_ids"].to(dev)[:, :1500]
                cache1 = make_cache(legacy, dev)
                emb2 = embed(suffix_ids)
                S = suffix_ids.shape[1]
                attn2 = torch.ones((1, T + S), dtype=torch.long, device=dev)
                pos2 = torch.arange(T, T + S, device=dev).unsqueeze(0)
                o2 = qwen(inputs_embeds=emb2, past_key_values=cache1, attention_mask=attn2,
                          position_ids=pos2, use_cache=False)
                n = len(s.choices)
                probs.append(torch.softmax(o2.logits[0, -1, lab_all[:n]].float(), 0).tolist())
        gold = rows[s.id]["gold"]
        for b, j in enumerate(todo):
            p = probs[b]
            pred = max(range(len(p)), key=lambda k: p[k])
            rec = {"id": s.id, "sample": j, "gold": gold, "pred": pred,
                   "correct": int(pred == gold), "p": p,
                   "chain_len": lens[b], "truncated": lens[b] >= args.max_new_tokens,
                   "temperature": args.temperature, "top_p": args.top_p,
                   "chain": chains_text[b]}
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_new += 1
        fout.flush()
        if i % 5 == 0:
            print(f"[shard {args.shard}] {i}/{len(samples)} 新 {n_new} 条 {time.time()-t0:.0f}s",
                  flush=True)
    fout.close()
    print(f"[done] shard {args.shard} new {n_new} in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
