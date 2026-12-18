"""评测 loop_distill checkpoint：对 R=1..R_max 逐题 dump 预测 / 置信 / 选项分布。

用途：给"置信度驱动的隐空间思考"做 oracle 分析与置信度信号分析——
  · 每个 R 的逐题预测 → 可以算 oracle 选 R 的 headroom；
  · 每题的 4 类概率 → 可以算 max-prob / margin / 熵 等置信信号；
  · 不同 R 之间的一致性 / 分歧 → 可以算"多算有没有改变答案"的信号。

用法：
  CUDA_VISIBLE_DEVICES=0 python eval/eval_loop.py \
      --ckpt /ssd/yanjc/results/anchor/loop_k4_r4.pt \
      --out /ssd/yanjc/results/anchor/loop_k4_r4.per_r.json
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


def build_test_split(split_seed: int, test_frac: float, limit: int | None,
                     n_folds: int = 1, fold: int = 0):
    raw = [s for s in load_mmar(META, AUDIO_ROOT, limit=limit) if len(s.choices) == 4]
    samples = [s for s in raw if gold_index(s) is not None]
    test_groups = make_test_groups(samples, split_seed, test_frac, n_folds, fold)
    return [s for s in samples if video_id(s.id) in test_groups]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default="/ssd/yanjc/models/SALMONN-2-8B")
    ap.add_argument("--ckpt", required=True)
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
    loop_k = ck["loop_k"]
    loop_r = ck["loop_r"]
    lora_r = ck["lora_r"]
    share_steps = bool(ck.get("share_steps", False))
    eval_rs = args.eval_rs if args.eval_rs else list(range(1, loop_r + 1))
    test = build_test_split(args.split_seed, args.test_frac, args.limit,
                            args.n_folds, args.fold)
    print(f"[data] test {len(test)} 条  loop k={loop_k} R={loop_r} "
          f"lora_r={lora_r} shared={share_steps}  eval R={eval_rs}", flush=True)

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
    prelude, block = install_loop(qmodel, loop_k, loop_r, lora_r, share_steps,
                                  use_ckpt=False)
    for layer in block:
        layer.gradient_checkpointing = False

    missing, unexpected = llm.load_state_dict(ck["lora"], strict=False)
    print(f"[lora] 载入 {len(ck['lora'])} 个张量；缺失 {len(missing)}，多余 {len(unexpected)}",
          flush=True)

    emb = adapter.model.get_input_embeddings()
    anchor_param = torch.nn.Parameter(ck["anchor_vec"].to(emb.weight.device, emb.weight.dtype))
    adapter.model.set_input_embeddings(
        AnchorEmbedding(emb.weight.detach(), anchor_id, anchor_param))
    delta = ck["delta"].to(adapter.model.base_llm.device)

    out = {"ckpt": str(args.ckpt), "loop_k": loop_k, "loop_r": loop_r,
           "lora_r": lora_r, "share_steps": share_steps, "R": {}}

    for r_eval in eval_rs:
        set_steps(qmodel, prelude, block, r_eval, share_steps, use_ckpt=False)
        rows = []
        ok = 0
        with torch.inference_mode():
            for i, s in enumerate(test, 1):
                inputs = adapter.build_inputs(s.audio, render(s.question, s.choices))
                ids, attn = inputs["input_ids"], inputs["attention_mask"]
                anc = torch.tensor([[anchor_id]], dtype=ids.dtype, device=ids.device)
                ids = torch.cat([ids, anc], dim=1)
                attn = torch.cat([attn, torch.ones_like(anc)], dim=1)
                inputs = {k: v.to(args.device) for k, v in inputs.items() if hasattr(v, "to")}
                o = adapter.model(input_ids=ids.to(args.device),
                                  attention_mask=attn.to(args.device),
                                  audio_features=inputs["audio_features"],
                                  audio_lengths=inputs["audio_lengths"],
                                  audio_counts=inputs["audio_counts"],
                                  use_cache=False, num_logits_to_keep=1)
                logits = o.logits[0, -1, :][label_ids].float() + delta
                probs = torch.softmax(logits, dim=-1).cpu().tolist()
                pred = int(max(range(len(probs)), key=lambda k: probs[k]))
                g = gold_index(s)
                ok += int(pred == g)
                rows.append({"id": s.id, "pred": pred, "gold": g,
                             "conf": probs[pred], "probs": probs})
                if i % 50 == 0:
                    print(f"  [R={r_eval}] {i}/{len(test)}", flush=True)
        out["R"][str(r_eval)] = rows
        print(f"[R={r_eval}] 准确率 {100*ok/len(test):.2f}%  (n={len(test)})", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"[done] -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
