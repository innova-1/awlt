"""SALMONN-2 的音频条件 KV 状态注入其底座 Qwen3-8B 的可行性探针（两阶段）。

背景：SALMONN-2-8B 的底座是 Qwen3-8B（config.qwen_config.model_type=qwen3，36 层 /
8 KV 头 / head_dim 128，与 /ssd/common/LLMs/Qwen3-8B 同构；**不是 Qwen2.5**）。
音频经 SPEAR + connector 变成 embedding 后直接拼进 LLM 输入序列，因此 "SALMONN 的
KV 状态" 就是底座 LLM 在 [音频 + 题面] 上的 past_key_values。

阶段 1 (SALMONN)：逐题前向 use_cache=True，取 past_key_values（legacy tuple，CPU），
              同时记录 direct 读出概率。
阶段 2 (Qwen3-8B)：释放 SALMONN，把 KV 注入原始 Qwen3-8B（enable_thinking 模板），
              手动逐步贪心解码生成思维链，再把链尾 + "The correct answer is (" 前向读出。

用法：
  CUDA_VISIBLE_DEVICES=0 python eval/probes/kv_inject_salmonn.py --limit 3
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

from adapters import Salmonn2Adapter  # noqa: E402
from mmar_data import load_mmar  # noqa: E402

LETTERS = "ABCDEFGHIJ"
META = "/ssd/yanjc/Data/audio/mmar/meta/MMAR-meta.json"
AUDIO_ROOT = "/ssd/yanjc/Data/audio/mmar/extract"


def opt_body(s):
    opts = "\n".join(f"({LETTERS[k]}) {c}" for k, c in enumerate(s.choices))
    return f"Question: {s.question}\nOptions:\n{opts}\n"


def build_qwen_ids(tok, text, enable_thinking):
    rendered = tok.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=False,
        add_generation_prompt=True, enable_thinking=enable_thinking,
    )
    return tok(rendered, return_tensors="pt", add_special_tokens=False)["input_ids"]


def make_cache(legacy, device):
    from transformers.cache_utils import DynamicCache
    c = DynamicCache()
    for i, (k, v) in enumerate(legacy):
        c.update(k.to(device), v.to(device), i)
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--salmonn", default="/ssd/yanjc/models/SALMONN-2-8B")
    ap.add_argument("--qwen", default="/ssd/common/LLMs/Qwen3-8B")
    ap.add_argument("--limit", type=int, default=3)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="/home/yanjc/awlt_results/kv_inject_probe.json")
    ap.add_argument("--kv-dir", default="/home/yanjc/awlt_results/kv_probe_cache")
    ap.add_argument("--skip-phase1", action="store_true")
    args = ap.parse_args()

    samples = load_mmar(META, AUDIO_ROOT, limit=args.limit)
    out_path = Path(args.out)
    kv_dir = Path(args.kv_dir); kv_dir.mkdir(parents=True, exist_ok=True)
    state_file = kv_dir / "phase1.json"

    if not args.skip_phase1:
        ad = Salmonn2Adapter(args.salmonn, device=args.device, dtype="bfloat16")
        ad.load()
        proc, smodel = ad.processor, ad.model
        lab = [proc.tokenizer.encode(c, add_special_tokens=False)[0] for c in LETTERS[:4]]
        p1 = {}
        t0 = time.time()
        for i, s in enumerate(samples, 1):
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
            T = int(legacy[0][0].shape[2])
            p_direct = torch.softmax(out.logits[0, -1, lab].float(), 0).tolist()
            gold = s.choices.index(s.answer) if s.answer in s.choices else -1
            torch.save(legacy, kv_dir / f"{s.id.replace('/', '_')}.pt")
            p1[s.id] = {"text_len": int(inp["input_ids"].shape[1]), "kv_len": T,
                        "p_direct": p_direct, "gold": gold}
            print(f"[phase1 {i}/{len(samples)}] id={s.id} kv_len={T} "
                  f"direct={p_direct} gold={gold} ({time.time()-t0:.0f}s)", flush=True)
        state_file.write_text(json.dumps(p1), encoding="utf-8")
        del smodel, ad
        gc.collect(); torch.cuda.empty_cache()
    else:
        p1 = json.loads(state_file.read_text(encoding="utf-8"))

    # ---- 阶段 2：Qwen3-8B + 注入 KV ----
    from transformers import AutoModelForCausalLM
    qwen = AutoModelForCausalLM.from_pretrained(
        args.qwen, torch_dtype=torch.bfloat16, device_map=args.device)
    qwen.eval()
    tok = qwen.config  # placeholder
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.qwen)
    lab = [tok.encode(c, add_special_tokens=False)[0] for c in LETTERS[:4]]
    eos = {tok.eos_token_id, 151645}
    print(f"[phase2] qwen loaded: layers={qwen.config.num_hidden_layers} "
          f"kv_heads={qwen.config.num_key_value_heads} head_dim={qwen.config.head_dim}",
          flush=True)

    rows = []
    for i, s in enumerate(samples, 1):
        legacy = torch.load(kv_dir / f"{s.id.replace('/', '_')}.pt", map_location="cpu")
        cache0 = make_cache(legacy, args.device)
        T = int(legacy[0][0].shape[2])
        body = opt_body(s)
        ids = build_qwen_ids(tok, body + "Think step by step, then choose the correct option.",
                             enable_thinking=True).to(args.device)
        emb = qwen.get_input_embeddings()(ids)
        L = ids.shape[1]
        attn = torch.ones((1, T + L), dtype=torch.long, device=args.device)
        pos = torch.arange(T, T + L, device=args.device).unsqueeze(0)
        t0 = time.time()
        with torch.inference_mode():
            o = qwen(inputs_embeds=emb, past_key_values=cache0, attention_mask=attn,
                     position_ids=pos, use_cache=True)
        new_tokens = []
        cur_logits = o.logits[0, -1]
        cur_pos = T + L
        with torch.inference_mode():
            for step in range(args.max_new_tokens):
                nxt = int(cur_logits.argmax())
                if nxt in eos:
                    break
                new_tokens.append(nxt)
                e = qwen.get_input_embeddings()(torch.tensor([[nxt]], device=args.device))
                attn = torch.ones((1, cur_pos + 1), dtype=torch.long, device=args.device)
                pos = torch.tensor([[cur_pos]], device=args.device)
                o = qwen(inputs_embeds=e, past_key_values=cache0, attention_mask=attn,
                         position_ids=pos, use_cache=True)
                cur_logits = o.logits[0, -1]
                cur_pos += 1
        chain = tok.decode(new_tokens, skip_special_tokens=True)
        # 链末读出：重新注入原始 KV，前向 [chain + 答案前缀]（截断到 1500 token）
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
        p_chain = torch.softmax(o2.logits[0, -1, lab].float(), 0).tolist()
        pred_direct = max(range(4), key=lambda k: p1[s.id]["p_direct"][k])
        pred_chain = max(range(4), key=lambda k: p_chain[k])
        row = {"id": s.id, "gold": p1[s.id]["gold"], "kv_len": T, "prompt_len": L,
               "p_direct": p1[s.id]["p_direct"], "pred_direct": pred_direct,
               "p_chain": p_chain, "pred_chain": pred_chain, "chain": chain,
               "chain_len": len(new_tokens), "sec": round(time.time() - t0, 1)}
        rows.append(row)
        print(f"[phase2 {i}/{len(samples)}] gold={row['gold']} direct={pred_direct} "
              f"chain={pred_chain} tokens={len(new_tokens)} {row['sec']}s "
              f"head={chain[:120]!r}", flush=True)
        out_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[done]", flush=True)


if __name__ == "__main__":
    main()
