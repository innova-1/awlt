"""全量 MMAR（1000 题）上的 SALMONN KV → Qwen3-8B 注入三阶段评测。

  phase kv     : SALMONN forward(use_cache=True) 抽每题 [音频+题面] 的 KV 存盘，
                 同时记录 SALMONN 自身 direct 读出概率；
  phase direct : Qwen3-8B 注入 KV 后直接读出（不生成链，enable_thinking=False）；
  phase chain  : Qwen3-8B 注入 KV 后贪心生成思维链（enable_thinking=True），
                 再做链末读出。

每个阶段可断点续跑（按已完成 id 跳过）。

用法：
  CUDA_VISIBLE_DEVICES=0 python eval/probes/kv_inject_mmar.py --phase kv
  CUDA_VISIBLE_DEVICES=0 python eval/probes/kv_inject_mmar.py --phase direct
  CUDA_VISIBLE_DEVICES=0 python eval/probes/kv_inject_mmar.py --phase chain --max-new-tokens 1024
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "eval" / "probes"))

from adapters import Salmonn2Adapter  # noqa: E402
from mmar_data import load_mmar  # noqa: E402
from kv_inject_salmonn import LETTERS, make_cache, opt_body  # noqa: E402

META = "/ssd/yanjc/Data/audio/mmar/meta/MMAR-meta.json"
AUDIO_ROOT = "/ssd/yanjc/Data/audio/mmar/extract"


def save_json(path, obj):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["kv", "direct", "chain"])
    ap.add_argument("--salmonn", default="/ssd/yanjc/models/SALMONN-2-8B")
    ap.add_argument("--qwen", default="/ssd/common/LLMs/Qwen3-8B")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out-dir", default="/home/yanjc/awlt_results/kv_mmar")
    args = ap.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    kv_dir = out_dir / "kv"; kv_dir.mkdir(exist_ok=True)
    samples = load_mmar(META, AUDIO_ROOT)
    samples = samples[args.skip:]
    if args.limit:
        samples = samples[:args.limit]
    print(f"[data] {len(samples)} 题 (skip={args.skip})", flush=True)

    if args.phase == "kv":
        ad = Salmonn2Adapter(args.salmonn, device=args.device, dtype="bfloat16")
        ad.load()
        proc, smodel = ad.processor, ad.model
        lab_all = [proc.tokenizer.encode(c, add_special_tokens=False)[0] for c in LETTERS[:6]]
        out_path = out_dir / "kv_rows.json"
        rows = json.loads(out_path.read_text()) if out_path.exists() else {}
        t0 = time.time()
        for i, s in enumerate(samples, 1):
            if s.id in rows and (kv_dir / f"{s.id.replace('/', '_')}.pt").exists():
                continue
            body = opt_body(s)
            instr = body + "The correct answer is ("
            wav, sr = ad._load_wav(s.audio)
            inp = proc(audios=[{"array": wav, "sampling_rate": sr}], instruction=instr)
            inp = {k: v.to(args.device) for k, v in inp.items() if hasattr(v, "to")}
            with torch.inference_mode():
                out = smodel(input_ids=inp["input_ids"], attention_mask=inp["attention_mask"],
                             audio_features=inp["audio_features"],
                             audio_lengths=inp["audio_lengths"],
                             audio_counts=inp["audio_counts"], use_cache=True)
            legacy = tuple((k.cpu(), v.cpu()) for k, v in out.past_key_values.to_legacy_cache())
            torch.save(legacy, kv_dir / f"{s.id.replace('/', '_')}.pt")
            n = len(s.choices)
            p = torch.softmax(out.logits[0, -1, lab_all[:n]].float(), 0).tolist()
            gold = s.choices.index(s.answer) if s.answer in s.choices else -1
            rows[s.id] = {"gold": gold, "p_direct": p, "kv_len": int(legacy[0][0].shape[2]),
                          "n": n}
            if i % 10 == 0:
                save_json(out_path, rows)
                print(f"[kv {i}/{len(samples)}] {time.time()-t0:.0f}s", flush=True)
        save_json(out_path, rows)
        print("[kv done]", flush=True)
        return

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.qwen)
    qwen = AutoModelForCausalLM.from_pretrained(args.qwen, torch_dtype=torch.bfloat16,
                                                device_map=args.device).eval()
    lab_all = [tok.encode(c, add_special_tokens=False)[0] for c in LETTERS[:6]]
    eos = {tok.eos_token_id, 151645}
    print(f"[qwen] loaded; layers={qwen.config.num_hidden_layers}", flush=True)

    if args.phase == "direct":
        out_path = out_dir / "direct_rows.json"
        rows = json.loads(out_path.read_text()) if out_path.exists() else {}
        t0 = time.time()
        for i, s in enumerate(samples, 1):
            if s.id in rows:
                continue
            body = opt_body(s)
            rendered = tok.apply_chat_template(
                [{"role": "user", "content": body + "The correct answer is ("}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False)
            ids = tok(rendered, return_tensors="pt", add_special_tokens=False)["input_ids"]
            legacy = torch.load(kv_dir / f"{s.id.replace('/', '_')}.pt", map_location="cpu")
            T = int(legacy[0][0].shape[2])
            cache = make_cache(legacy, args.device)
            emb = qwen.get_input_embeddings()(ids.to(args.device))
            L = ids.shape[1]
            attn = torch.ones((1, T + L), dtype=torch.long, device=args.device)
            pos = torch.arange(T, T + L, device=args.device).unsqueeze(0)
            with torch.inference_mode():
                o = qwen(inputs_embeds=emb, past_key_values=cache, attention_mask=attn,
                         position_ids=pos, use_cache=False)
            n = len(s.choices)
            p = torch.softmax(o.logits[0, -1, lab_all[:n]].float(), 0).tolist()
            rows[s.id] = {"p": p}
            if i % 10 == 0:
                save_json(out_path, rows)
                print(f"[direct {i}/{len(samples)}] {time.time()-t0:.0f}s", flush=True)
        save_json(out_path, rows)
        print("[direct done]", flush=True)
        return

    # phase chain
    out_path = out_dir / "chain_rows.json"
    rows = json.loads(out_path.read_text()) if out_path.exists() else {}
    t0 = time.time()
    for i, s in enumerate(samples, 1):
        if s.id in rows:
            continue
        body = opt_body(s)
        rendered = tok.apply_chat_template(
            [{"role": "user", "content": body + "Think step by step, then choose the correct option."}],
            tokenize=False, add_generation_prompt=True, enable_thinking=True)
        ids = tok(rendered, return_tensors="pt", add_special_tokens=False)["input_ids"].to(args.device)
        legacy = torch.load(kv_dir / f"{s.id.replace('/', '_')}.pt", map_location="cpu")
        T = int(legacy[0][0].shape[2])
        cache = make_cache(legacy, args.device)
        emb = qwen.get_input_embeddings()(ids)
        L = ids.shape[1]
        attn = torch.ones((1, T + L), dtype=torch.long, device=args.device)
        pos = torch.arange(T, T + L, device=args.device).unsqueeze(0)
        with torch.inference_mode():
            o = qwen(inputs_embeds=emb, past_key_values=cache, attention_mask=attn,
                     position_ids=pos, use_cache=True)
            new_tokens = []
            cur_logits = o.logits[0, -1]
            cur_pos = T + L
            for step in range(args.max_new_tokens):
                nxt = int(cur_logits.argmax())
                if nxt in eos:
                    break
                new_tokens.append(nxt)
                e = qwen.get_input_embeddings()(torch.tensor([[nxt]], device=args.device))
                attn = torch.ones((1, cur_pos + 1), dtype=torch.long, device=args.device)
                pos = torch.tensor([[cur_pos]], device=args.device)
                o = qwen(inputs_embeds=e, past_key_values=cache, attention_mask=attn,
                         position_ids=pos, use_cache=True)
                cur_logits = o.logits[0, -1]
                cur_pos += 1
        chain = tok.decode(new_tokens, skip_special_tokens=True)
        suffix_ids = tok(chain + "\nThe correct answer is (", return_tensors="pt",
                         add_special_tokens=False)["input_ids"].to(args.device)[:, :1500]
        cache1 = make_cache(legacy, args.device)
        emb2 = qwen.get_input_embeddings()(suffix_ids)
        S = suffix_ids.shape[1]
        attn2 = torch.ones((1, T + S), dtype=torch.long, device=args.device)
        pos2 = torch.arange(T, T + S, device=args.device).unsqueeze(0)
        with torch.inference_mode():
            o2 = qwen(inputs_embeds=emb2, past_key_values=cache1, attention_mask=attn2,
                      position_ids=pos2, use_cache=False)
        n = len(s.choices)
        p_chain = torch.softmax(o2.logits[0, -1, lab_all[:n]].float(), 0).tolist()
        rows[s.id] = {"chain": chain, "chain_len": len(new_tokens),
                      "truncated": len(new_tokens) >= args.max_new_tokens,
                      "p": p_chain}
        if i % 5 == 0:
            save_json(out_path, rows)
            print(f"[chain {i}/{len(samples)}] {time.time()-t0:.0f}s len={len(new_tokens)}",
                  flush=True)
    save_json(out_path, rows)
    print("[chain done]", flush=True)


if __name__ == "__main__":
    main()
