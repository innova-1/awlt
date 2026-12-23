"""SALMONN KV 注入 Qwen3-14B 的 direct 读出探测。

SALMONN 底座 Qwen3-8B: 36 层 / 8 KV heads / head_dim 128 / hidden 4096
Qwen3-14B:              40 层 / 8 KV heads / head_dim 128 / hidden 5120
KV 每头形状一致，按层最近邻映射（40 目标层 -> 36 源层）直接注入，测 4 选 1 direct 读出。
与 Qwen3-8B 的 direct 读出（kv_inject_mmar.py direct 阶段）对比。

用法：
  CUDA_VISIBLE_DEVICES=5 python eval/probes/kv_inject_qwen14.py --limit 50 \
      --out /home/yanjc/awlt_results/kv_mmar/direct_rows_qwen14.json
"""
from __future__ import annotations

import argparse
import json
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


def layer_map(n_src: int, n_dst: int):
    """目标层 -> 最近源层（线性位置匹配，同 C2C k_nearest 的 K=1）。"""
    sp = [i / (n_src - 1) for i in range(n_src)]
    out = []
    for j in range(n_dst):
        dp = j / (n_dst - 1)
        out.append(min(range(n_src), key=lambda i: abs(sp[i] - dp)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qwen", default="/ssd/common/LLMs/Qwen3-14B")
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="/home/yanjc/awlt_results/kv_mmar/direct_rows_qwen14.json")
    ap.add_argument("--kv-dir", default="/home/yanjc/awlt_results/kv_mmar/kv")
    ap.add_argument("--rows", default="/home/yanjc/awlt_results/kv_mmar/kv_rows.json")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    samples = load_mmar(META, AUDIO_ROOT)
    rows = json.loads(Path(args.rows).read_text())
    use = [s for s in samples if s.id in rows and rows[s.id].get("gold", -1) >= 0
           and len(s.choices) == 4][:args.limit]
    print(f"[data] {len(use)} 题", flush=True)

    tok = AutoTokenizer.from_pretrained(args.qwen)
    qwen = AutoModelForCausalLM.from_pretrained(
        args.qwen, torch_dtype=torch.bfloat16, device_map=args.device).eval()
    n_dst = qwen.config.num_hidden_layers
    n_src = 36
    lmap = layer_map(n_src, n_dst)
    print(f"[model] layers={n_dst} kv_heads={qwen.config.num_key_value_heads} "
          f"head_dim={qwen.config.head_dim} map={lmap}", flush=True)

    from transformers.cache_utils import DynamicCache
    lab_all = [tok.encode(c, add_special_tokens=False)[0] for c in LETTERS[:6]]

    out_path = Path(args.out)
    done = json.loads(out_path.read_text()) if out_path.exists() else {}
    t0 = time.time()
    correct = 0; n_done = 0
    for i, s in enumerate(use, 1):
        if s.id in done:
            continue
        body = opt_body(s)
        rendered = tok.apply_chat_template(
            [{"role": "user", "content": body + "The correct answer is ("}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = tok(rendered, return_tensors="pt", add_special_tokens=False)["input_ids"].to(args.device)
        legacy = torch.load(Path(args.kv_dir) / f"{s.id.replace('/', '_')}.pt", map_location="cpu")
        T = int(legacy[0][0].shape[2])
        cache = DynamicCache()
        for j in range(n_dst):
            k, v = legacy[lmap[j]]
            cache.update(k.to(args.device), v.to(args.device), j)
        emb = qwen.get_input_embeddings()(ids)
        L = ids.shape[1]
        attn = torch.ones((1, T + L), dtype=torch.long, device=args.device)
        pos = torch.arange(T, T + L, device=args.device).unsqueeze(0)
        with torch.inference_mode():
            o = qwen(inputs_embeds=emb, past_key_values=cache, attention_mask=attn,
                     position_ids=pos, use_cache=False)
        n = len(s.choices)
        p = torch.softmax(o.logits[0, -1, lab_all[:n]].float(), 0).cpu().tolist()
        gold = rows[s.id]["gold"]
        pred = max(range(n), key=lambda k: p[k])
        done[s.id] = {"p": p, "gold": gold, "pred": pred}
        n_done += 1
        correct += int(pred == gold)
        if i % 10 == 0:
            out_path.write_text(json.dumps(done, ensure_ascii=False), encoding="utf-8")
            print(f"[eval {i}/{len(use)}] acc {100*correct/max(1,n_done):.1f}% "
                  f"{time.time()-t0:.0f}s", flush=True)
    out_path.write_text(json.dumps(done, ensure_ascii=False), encoding="utf-8")
    print(f"[done] acc {100*correct/max(1,n_done):.2f}%  n={n_done}", flush=True)


if __name__ == "__main__":
    main()
