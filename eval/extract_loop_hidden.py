"""从 loop checkpoint 提取训练/测试题的末位隐状态 + 选项概率（各 R）。

用于训练"置信度探针"：用隐状态预测模型是否答对，作为置信度/路由信号，
和现有 max-prob 信号对比。

输出（torch.save）：
  {"meta": {...},
   "train": [{id, gold, R: {r: {h (float16, 4096), probs (4)}}}],
   "test":  [...]}

用法：
  CUDA_VISIBLE_DEVICES=2 python eval/extract_loop_hidden.py \
      --ckpt /ssd/yanjc/results/anchor/loop_k4_r4.pt \
      --out /ssd/yanjc/results/anchor/loop_k4_r4.hidden.pt
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "train"))

from adapters import Salmonn2Adapter  # noqa: E402
from mmar_data import load_mmar  # noqa: E402
from readout import resolve_label_ids  # noqa: E402
from anchor_distill import AnchorEmbedding, gold_index, video_id, render  # noqa: E402
from loop_distill import install_loop, set_steps, make_test_groups  # noqa: E402

META = "/ssd/yanjc/Data/audio/mmar/meta/MMAR-meta.json"
AUDIO_ROOT = "/ssd/yanjc/Data/audio/mmar/extract"
ANCHOR = "<|answer|>"
N_LABELS = 4


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default="/ssd/yanjc/models/SALMONN-2-8B")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--teacher", default="/ssd/yanjc/results/anchor/teacher.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--n-folds", type=int, default=1)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--eval-rs", type=int, nargs="+", default=None)
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    loop_k, loop_r, lora_r = ck["loop_k"], ck["loop_r"], ck["lora_r"]
    share_steps = bool(ck.get("share_steps", False))
    eval_rs = args.eval_rs if args.eval_rs else list(range(1, loop_r + 1))

    teacher_raw = json.loads(Path(args.teacher).read_text(encoding="utf-8"))
    teacher_ids = {r["id"] for r in teacher_raw["rows"]}
    raw = [s for s in load_mmar(META, AUDIO_ROOT, limit=args.limit) if len(s.choices) == 4]
    samples = [s for s in raw if gold_index(s) is not None]
    test_groups = make_test_groups(samples, args.split_seed, args.test_frac,
                                   args.n_folds, args.fold)
    train = [s for s in samples if video_id(s.id) not in test_groups and s.id in teacher_ids]
    test = [s for s in samples if video_id(s.id) in test_groups]
    print(f"[data] train {len(train)} / test {len(test)}  R={eval_rs}", flush=True)

    adapter = Salmonn2Adapter(args.model_path, device=args.device, dtype="bfloat16")
    adapter.load()
    tok = adapter.processor.tokenizer
    if ANCHOR not in tok.get_vocab():
        tok.add_special_tokens({"additional_special_tokens": [ANCHOR]})
        adapter.model.resize_token_embeddings(len(tok))
    anchor_id = tok.convert_tokens_to_ids(ANCHOR)
    label_ids = resolve_label_ids(tok, N_LABELS)

    for p in adapter.model.parameters():
        p.requires_grad_(False)
    llm = adapter.model.base_llm
    qmodel = llm.model
    prelude, block = install_loop(qmodel, loop_k, loop_r, lora_r, share_steps, use_ckpt=False)
    for layer in block:
        layer.gradient_checkpointing = False
    missing, unexpected = llm.load_state_dict(ck["lora"], strict=False)
    print(f"[lora] missing {len(missing)} unexpected {len(unexpected)}", flush=True)

    emb = adapter.model.get_input_embeddings()
    anchor_param = torch.nn.Parameter(ck["anchor_vec"].to(emb.weight.device, emb.weight.dtype))
    adapter.model.set_input_embeddings(
        AnchorEmbedding(emb.weight.detach(), anchor_id, anchor_param))
    delta = ck["delta"].to(llm.device)

    captured = {}

    def hook(mod, inp, out):
        captured["h"] = out.last_hidden_state[:, -1, :].detach().float().cpu()

    handle = qmodel.register_forward_hook(hook)

    def extract(split_name, items):
        res = []
        with torch.inference_mode():
            for i, s in enumerate(items, 1):
                inputs = adapter.build_inputs(s.audio, render(s.question, s.choices))
                ids, attn = inputs["input_ids"], inputs["attention_mask"]
                anc = torch.tensor([[anchor_id]], dtype=ids.dtype, device=ids.device)
                ids = torch.cat([ids, anc], dim=1)
                attn = torch.cat([attn, torch.ones_like(anc)], dim=1)
                inputs = {k: v.to(args.device) for k, v in inputs.items() if hasattr(v, "to")}
                row = {"id": s.id, "gold": gold_index(s), "R": {}}
                for r_eval in eval_rs:
                    set_steps(qmodel, prelude, block, r_eval, share_steps, use_ckpt=False)
                    o = adapter.model(input_ids=ids.to(args.device),
                                      attention_mask=attn.to(args.device),
                                      audio_features=inputs["audio_features"],
                                      audio_lengths=inputs["audio_lengths"],
                                      audio_counts=inputs["audio_counts"],
                                      use_cache=False, num_logits_to_keep=1)
                    logits = o.logits[0, -1, :][label_ids].float() + delta
                    probs = torch.softmax(logits, dim=-1).cpu()
                    h = captured["h"][0].to(torch.float16)
                    row["R"][str(r_eval)] = {"h": h, "probs": probs.tolist()}
                res.append(row)
                if i % 100 == 0:
                    print(f"  [{split_name}] {i}/{len(items)}", flush=True)
        return res

    out = {"meta": {"ckpt": str(args.ckpt), "loop_k": loop_k, "loop_r": loop_r,
                    "lora_r": lora_r, "share_steps": share_steps,
                    "eval_rs": eval_rs, "split_seed": args.split_seed,
                    "test_frac": args.test_frac},
           "train": extract("train", train), "test": extract("test", test)}
    handle.remove()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, args.out)
    print(f"[done] -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
