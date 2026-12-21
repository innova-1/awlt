"""对照：把 SALMONN 的 KV 注入 Qwen3-8B 后，直接读出（不生成链）准确率多少。

用于把 50 题探针里的 +6pp 拆成两部分：
  (a) 模型从 SALMONN 底座换成原始 Qwen3-8B（带同一音频 KV）带来的差；
  (b) 生成 thinking 链（链末读出）带来的差。

用法：
  CUDA_VISIBLE_DEVICES=0 python eval/probes/kv_inject_direct_readout.py \
      --probe /home/yanjc/awlt_results/kv_inject_probe50.json \
      --kv-dir /home/yanjc/awlt_results/kv_probe50_cache
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "eval" / "probes"))

from kv_inject_salmonn import LETTERS, make_cache  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", default="/home/yanjc/awlt_results/kv_inject_probe50.json")
    ap.add_argument("--kv-dir", default="/home/yanjc/awlt_results/kv_probe50_cache")
    ap.add_argument("--qwen", default="/ssd/common/LLMs/Qwen3-8B")
    ap.add_argument("--out", default="/home/yanjc/awlt_results/kv_inject_direct50.json")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.cache_utils import DynamicCache

    rows = json.loads(Path(args.probe).read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(args.qwen)
    qwen = AutoModelForCausalLM.from_pretrained(args.qwen, torch_dtype=torch.bfloat16,
                                                device_map=args.device).eval()
    lab = [tok.encode(c, add_special_tokens=False)[0] for c in LETTERS[:4]]

    # 题面直接从 probe 的 phase1 文本重建：用与 SALMONN 读出完全一致的指令
    from mmar_data import load_mmar
    samples = load_mmar("/ssd/yanjc/Data/audio/mmar/meta/MMAR-meta.json",
                        "/ssd/yanjc/Data/audio/mmar/extract", limit=len(rows))
    smap = {s.id: s for s in samples}
    out = []
    for i, r in enumerate(rows, 1):
        s = smap[r["id"]]
        opts = "\n".join(f"({LETTERS[k]}) {c}" for k, c in enumerate(s.choices))
        body = f"Question: {s.question}\nOptions:\n{opts}\n"
        rendered = tok.apply_chat_template(
            [{"role": "user", "content": body + "The correct answer is ("}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = tok(rendered, return_tensors="pt", add_special_tokens=False)["input_ids"]
        legacy = torch.load(Path(args.kv_dir) / f"{s.id.replace('/', '_')}.pt", map_location="cpu")
        T = int(legacy[0][0].shape[2])
        cache = make_cache(legacy, args.device)
        emb = qwen.get_input_embeddings()(ids.to(args.device))
        L = ids.shape[1]
        attn = torch.ones((1, T + L), dtype=torch.long, device=args.device)
        pos = torch.arange(T, T + L, device=args.device).unsqueeze(0)
        with torch.inference_mode():
            o = qwen(inputs_embeds=emb, past_key_values=cache, attention_mask=attn,
                     position_ids=pos, use_cache=False)
        p = torch.softmax(o.logits[0, -1, lab].float(), 0).tolist()
        pred = max(range(4), key=lambda k: p[k])
        gold = r.get("gold", -1)
        out.append({"id": s.id, "gold": gold, "pred_kv_direct": pred, "p_kv_direct": p})
        if i % 10 == 0:
            print(f"[{i}/{len(rows)}]", flush=True)
    n = sum(1 for r in out if r["gold"] >= 0)
    acc = sum(r["pred_kv_direct"] == r["gold"] for r in out if r["gold"] >= 0) / n
    print(f"kv_direct acc {100*acc:.2f}% (n={n})", flush=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
