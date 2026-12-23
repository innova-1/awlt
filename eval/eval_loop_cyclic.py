"""对 loop 模型做循环位移评测（位置边缘化去偏），与 OOF per_r.json 对齐。

每道题把 k 个选项做 k 次循环位移，每次做 R=4 单次前向（中间隐状态读出等价于
逐 R 单独跑），把 k 次概率向量按内容对齐后平均，再 argmax。

输出：
  out.json -- {"R": {"1": [...], "2": [...], "3": [...], "4": [...], "cyclic": [...]}}
  每条 {"id", "pred", "gold", "conf", "probs"}
  cyclic 条目另加 {"rot_probs": [[...]*k], "rot_preds": [[...]*k]}

用法（5 折并行，fold=0..4）：
  CUDA_VISIBLE_DEVICES=0 python eval/eval_loop_cyclic.py \
      --ckpt /ssd/yanjc/results/anchor/loop_cv5_f0.pt \
      --fold 0 --out /ssd/yanjc/results/anchor/loop_cv5_f0.cyclic.json

合并后与 loop_cv5_oof_e12.per_r.json 格式相同，可直接喂 analyze_loop_routing.py。
"""
from __future__ import annotations
import argparse, json, random, sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "train"))

from adapters import Salmonn2Adapter
from mmar_data import load_mmar
from readout import resolve_label_ids
from anchor_distill import AnchorEmbedding, gold_index, video_id, render
from loop_distill import install_loop, set_steps, make_test_groups

META = "/ssd/yanjc/Data/audio/mmar/meta/MMAR-meta.json"
AUDIO_ROOT = "/ssd/yanjc/Data/audio/mmar/extract"
ANCHOR = "<|answer|>"
N_LABELS = 4
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def render_rot(question, choices, rot, alphabet="ABCD"):
    k = len(choices)
    rotated = [choices[(j - rot) % k] for j in range(k)]
    opts = [f"({alphabet[i]}) {c}" for i, c in enumerate(rotated)]
    return question + "\n" + "\n".join(opts) + "\n\nAnswer with the option's letter and its full text."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default="/ssd/yanjc/models/SALMONN-2-8B")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--eval-rs", type=int, nargs="+", default=[1, 2, 3, 4])
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    loop_k = ck["loop_k"]; loop_r = ck["loop_r"]; lora_r = ck["lora_r"]
    share_steps = bool(ck.get("share_steps", False))

    raw = [s for s in load_mmar(META, AUDIO_ROOT, limit=args.limit) if len(s.choices) == 4]
    samples = [s for s in raw if gold_index(s) is not None]
    test_groups = make_test_groups(samples, args.split_seed, args.test_frac,
                                   args.n_folds, args.fold)
    test = [s for s in samples if video_id(s.id) in test_groups]
    print(f"[data] fold={args.fold} test={len(test)} loop_k={loop_k} R={loop_r}", flush=True)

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
    print(f"[lora] 载入 {len(ck['lora'])} 个张量 missing={len(missing)}", flush=True)
    emb = adapter.model.get_input_embeddings()
    anchor_param = torch.nn.Parameter(ck["anchor_vec"].to(emb.weight.device, emb.weight.dtype))
    adapter.model.set_input_embeddings(
        AnchorEmbedding(emb.weight.detach(), anchor_id, anchor_param))
    delta = ck["delta"].to(adapter.model.base_llm.device)

    out = {"ckpt": str(args.ckpt), "fold": args.fold, "loop_k": loop_k,
           "loop_r": loop_r, "lora_r": lora_r, "R": {str(r): [] for r in args.eval_rs},
           "cyclic": []}
    total_ok = {r: 0 for r in args.eval_rs}; cyclic_ok = 0

    with torch.inference_mode():
        for i, s in enumerate(test, 1):
            g = gold_index(s); k = len(s.choices)
            inputs_base = adapter.build_inputs(s.audio, render(s.question, s.choices))

            # --- R=1..4 standard readout (one forward at R=max then read intermediate) ---
            # R=max forward
            set_steps(qmodel, prelude, block, max(args.eval_rs), share_steps, use_ckpt=False)
            inp = {kk: vv.to(args.device) for kk, vv in inputs_base.items() if hasattr(vv, "to")}
            ids = inp["input_ids"]; attn = inp["attention_mask"]
            anc = torch.tensor([[anchor_id]], dtype=ids.dtype, device=ids.device)
            ids = torch.cat([ids, anc], dim=1)
            attn = torch.cat([attn, torch.ones_like(anc)], dim=1)
            o = adapter.model(input_ids=ids, attention_mask=attn,
                              audio_features=inp["audio_features"],
                              audio_lengths=inp["audio_lengths"],
                              audio_counts=inp["audio_counts"],
                              use_cache=False, num_logits_to_keep=1)
            logits = o.logits[0, -1, :][label_ids].float() + delta
            probs_r4 = torch.softmax(logits, dim=-1).cpu().tolist()
            pred_r4 = int(max(range(k), key=lambda j: probs_r4[j]))
            total_ok[max(args.eval_rs)] += int(pred_r4 == g)
            out["R"][str(max(args.eval_rs))].append(
                {"id": s.id, "pred": pred_r4, "gold": g, "conf": probs_r4[pred_r4], "probs": probs_r4})

            # other Rs via separate forwards
            for r in [rv for rv in args.eval_rs if rv != max(args.eval_rs)]:
                set_steps(qmodel, prelude, block, r, share_steps, use_ckpt=False)
                o2 = adapter.model(input_ids=ids, attention_mask=attn,
                                   audio_features=inp["audio_features"],
                                   audio_lengths=inp["audio_lengths"],
                                   audio_counts=inp["audio_counts"],
                                   use_cache=False, num_logits_to_keep=1)
                lg2 = o2.logits[0, -1, :][label_ids].float() + delta
                probs_r = torch.softmax(lg2, dim=-1).cpu().tolist()
                pred_r = int(max(range(k), key=lambda j: probs_r[j]))
                total_ok[r] += int(pred_r == g)
                out["R"][str(r)].append(
                    {"id": s.id, "pred": pred_r, "gold": g, "conf": probs_r[pred_r], "probs": probs_r})

            # --- cyclic: k rotations, R=4, aggregate by content ---
            set_steps(qmodel, prelude, block, max(args.eval_rs), share_steps, use_ckpt=False)
            content_probs = [0.0] * k   # sum of p(this_content) across rotations
            rot_probs_all = []; rot_preds_all = []
            for rot in range(k):
                instr_rot = render_rot(s.question, s.choices, rot)
                inp_r = adapter.build_inputs(s.audio, instr_rot)
                inp_r = {kk: vv.to(args.device) for kk, vv in inp_r.items() if hasattr(vv, "to")}
                ids_r = inp_r["input_ids"]; attn_r = inp_r["attention_mask"]
                ids_r = torch.cat([ids_r, anc], dim=1)
                attn_r = torch.cat([attn_r, torch.ones_like(anc)], dim=1)
                o_r = adapter.model(input_ids=ids_r, attention_mask=attn_r,
                                    audio_features=inp_r["audio_features"],
                                    audio_lengths=inp_r["audio_lengths"],
                                    audio_counts=inp_r["audio_counts"],
                                    use_cache=False, num_logits_to_keep=1)
                lg_r = o_r.logits[0, -1, :][label_ids].float() + delta
                pr = torch.softmax(lg_r[:k], dim=-1).cpu().tolist()
                rot_probs_all.append(pr)
                rot_pred = int(max(range(k), key=lambda j: pr[j]))
                rot_preds_all.append(rot_pred)
                for pos in range(k):
                    content_idx = (pos - rot) % k
                    content_probs[content_idx] += pr[pos] / k
            pred_cyc = int(max(range(k), key=lambda j: content_probs[j]))
            conf_cyc = content_probs[pred_cyc]
            cyclic_ok += int(pred_cyc == g)
            out["cyclic"].append({"id": s.id, "pred": pred_cyc, "gold": g,
                                  "conf": conf_cyc, "probs": content_probs,
                                  "rot_probs": rot_probs_all, "rot_preds": rot_preds_all})

            if i % 20 == 0:
                print(f"[fold {args.fold}] {i}/{len(test)} "
                      f"R1={100*total_ok.get(1,0)/i:.1f} cyc={100*cyclic_ok/i:.1f}%", flush=True)

    for r in args.eval_rs:
        print(f"[R={r}] {100*total_ok[r]/len(test):.2f}%", flush=True)
    print(f"[cyclic] {100*cyclic_ok/len(test):.2f}%  (n={len(test)})", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"[done] -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
