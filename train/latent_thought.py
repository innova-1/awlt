"""隐空间思考 token（Coconut 式）：在输入末尾加 M 个可训练的连续 thought token，
每轮把它们在 LLM 末层的隐状态回灌成下一轮的输入嵌入，末轮从 thought 读出答案。

与 looped transformer（重复最后 k 层）的区别：
  · 循环发生在"隐空间 token"上，不是重复模型层；
  · 每一轮是一次完整前向（音频只编码一次，回灌的只是 thought 位置的嵌入）；
  · 训练 thought 嵌入 + LoRA(q_proj) + delta，损失为各轮 CE（deep supervision）+ 平均分布 CE。

用法（冒烟）：
  CUDA_VISIBLE_DEVICES=3 python train/latent_thought.py --limit 120 --epochs 1 \
    --n-folds 5 --fold 0 --out /tmp/latent_thought_smoke.pt
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "train"))

from adapters import Salmonn2Adapter  # noqa: E402
from mmar_data import load_mmar  # noqa: E402
from readout import resolve_label_ids  # noqa: E402
from anchor_distill import AnchorEmbedding, gold_index, video_id, render  # noqa: E402
from loop_distill import make_test_groups  # noqa: E402

META = "/ssd/yanjc/Data/audio/mmar/meta/MMAR-meta.json"
AUDIO_ROOT = "/ssd/yanjc/Data/audio/mmar/extract"
N_LABELS = 4


def ece_from_probs(probs, gold, bins=10):
    confs = probs.max(-1).values.cpu().numpy()
    preds = probs.argmax(-1).cpu().numpy()
    gold = gold.cpu().numpy() if torch.is_tensor(gold) else gold
    n = len(gold)
    tot = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        m = (confs >= lo) & ((confs < hi) | ((b == bins - 1) & (confs <= hi)))
        if m.sum() == 0:
            continue
        tot += m.sum() / n * abs(confs[m].mean() - (preds[m] == gold[m]).mean())
    return float(tot)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default="/ssd/yanjc/models/SALMONN-2-8B")
    ap.add_argument("--out", default="/ssd/yanjc/results/anchor/latent_thought.pt")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--n-thought", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--lora-r", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-3)       # latent / delta
    ap.add_argument("--latent-lr", type=float, default=5e-3)
    ap.add_argument("--lora-lr", type=float, default=1e-4)
    ap.add_argument("--lambda-ds", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--n-folds", type=int, default=1)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--init-from", default=None, help="续训：载入 latent/delta/lora")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    raw = [s for s in load_mmar(META, AUDIO_ROOT, limit=args.limit) if len(s.choices) == 4]
    samples = [s for s in raw if gold_index(s) is not None]
    tg = make_test_groups(samples, args.split_seed, args.test_frac, args.n_folds, args.fold)
    train = [s for s in samples if video_id(s.id) not in tg]
    test = [s for s in samples if video_id(s.id) in tg]
    print(f"[data] 训练 {len(train)} / 测试 {len(test)}  M={args.n_thought} R={args.rounds}", flush=True)

    adapter = Salmonn2Adapter(args.model_path, device=args.device, dtype="bfloat16")
    adapter.load()
    tok = adapter.processor.tokenizer
    label_ids = resolve_label_ids(tok, N_LABELS)

    for p in adapter.model.parameters():
        p.requires_grad_(False)

    # LoRA on q_proj（peft）
    from peft import LoraConfig, get_peft_model
    cfg = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r,
                     target_modules=["q_proj"], bias="none",
                     task_type="CAUSAL_LM")
    adapter.model.base_llm = get_peft_model(adapter.model.base_llm, cfg)
    llm = adapter.model.base_llm
    base_lm = llm.base_model.model        # 原始 Qwen3ForCausalLM
    qmodel = base_lm.model                 # Qwen3Model

    # 冻结主干、只留 LoRA；打梯度检查点
    base_lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    try:
        llm.enable_input_require_grads()
    except Exception:
        pass

    hidden = qmodel.config.hidden_size
    latent = nn.Parameter(torch.randn(1, args.n_thought, hidden, device=args.device) * 0.02)
    delta = nn.Parameter(torch.zeros(N_LABELS, device=args.device))
    if args.init_from:
        ck0 = torch.load(args.init_from, map_location="cpu", weights_only=False)
        with torch.no_grad():
            latent.copy_(ck0["latent"].to(args.device))
            delta.copy_(ck0["delta"].to(args.device))
        missing, unexpected = llm.load_state_dict(ck0["lora"], strict=False)
        print(f"[init] {args.init_from}: latent/delta 已载入; lora 缺失 {len(missing)} 多余 {len(unexpected)}",
              flush=True)

    W_label = base_lm.lm_head.weight[label_ids].detach().float()  # [4, hidden]

    captured = {}

    def hook(mod, inp, out):
        captured["h"] = out.last_hidden_state  # [1, T+M, hidden] post-norm

    handle = qmodel.register_forward_hook(hook)

    def forward_rounds(audio, question, choices, train_mode):
        inputs = adapter.build_inputs(audio, render(question, choices))
        ids, attn = inputs["input_ids"].to(args.device), inputs["attention_mask"].to(args.device)
        inp = {k: v.to(args.device) for k, v in inputs.items() if hasattr(v, "to")}
        with (torch.enable_grad() if train_mode else torch.inference_mode()):
            prepared = adapter.model.prepare_multimodal_inputs(
                ids, attn, inp["audio_features"], inp["audio_lengths"], inp["audio_counts"])
            emb0, exp_mask = prepared[0], prepared[1]   # [1, T, D], [1, T]
            M = args.n_thought
            mask = torch.cat([exp_mask, torch.ones(1, M, dtype=exp_mask.dtype, device=args.device)], dim=1)
            cur = torch.cat([emb0, latent.to(emb0.dtype).expand(1, M, hidden)], dim=1)
            hs_out, logits = [], []
            for r in range(args.rounds):
                captured.clear()
                llm(inputs_embeds=cur, attention_mask=mask, use_cache=False)
                h_lat = captured["h"][:, -M:, :]               # [1, M, D]
                h_last = h_lat[0, -1, :].float()
                lg = h_last @ W_label.T + delta
                hs_out.append(h_lat)
                logits.append(lg)
                if r + 1 < args.rounds:
                    cur = torch.cat([emb0, h_lat], dim=1)      # 回灌连续隐状态
        return logits

    params = [latent, delta] + [p for n, p in llm.named_parameters() if p.requires_grad and ("lora_" in n)]
    opt = torch.optim.AdamW([
        {"params": [latent, delta], "lr": args.latent_lr},
        {"params": [p for n, p in llm.named_parameters() if p.requires_grad and "lora_" in n],
         "lr": args.lora_lr},
    ])

    t0 = time.time()
    losses = []
    step = 0
    for ep in range(args.epochs):
        random.shuffle(train)
        for i, s in enumerate(train, 1):
            logits = forward_rounds(s.audio, s.question, s.choices, True)
            g = gold_index(s)
            tgt = torch.tensor(g, device=args.device)
            probs = [torch.softmax(lg, dim=-1) for lg in logits]
            p_avg = sum(probs) / len(probs)
            ce_avg = -torch.log(p_avg[tgt].clamp_min(1e-12))
            ce_ds = sum(-torch.log(p[tgt].clamp_min(1e-12)) for p in probs) / len(probs)
            loss = ce_avg + args.lambda_ds * ce_ds
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(float(loss.item())); step += 1
            if i % 50 == 0:
                print(f"[train] ep {ep+1} {i}/{len(train)} loss={sum(losses[-50:])/50:.3f} "
                      f"{(time.time()-t0)/step:.2f}s/条 "
                      f"显存 {torch.cuda.max_memory_allocated()/2**30:.1f} GiB", flush=True)

    # eval
    rows = []
    with torch.inference_mode():
        for s in test:
            logits = forward_rounds(s.audio, s.question, s.choices, False)
            probs = [torch.softmax(lg, dim=-1).cpu().tolist() for lg in logits]
            rows.append({"id": s.id, "gold": gold_index(s), "probs": probs})
    gold = torch.tensor([r["gold"] for r in rows])
    out = {}
    for r in range(args.rounds):
        pred = [max(range(4), key=lambda c: row["probs"][r][c]) for row in rows]
        acc = sum(p == g for p, g in zip(pred, gold.tolist())) / len(rows)
        ece = ece_from_probs(torch.tensor([row["probs"][r] for row in rows]), gold)
        out[f"R{r+1}"] = {"acc": acc, "ece": ece}
        print(f"[eval] round {r+1} acc {100*acc:.2f}%  ECE {100*ece:.2f}%", flush=True)
    ens = [max(range(4), key=lambda c: sum(row["probs"][r][c] for r in range(args.rounds))) for row in rows]
    acc_ens = sum(p == g for p, g in zip(ens, gold.tolist())) / len(rows)
    print(f"[eval] ens acc {100*acc_ens:.2f}%", flush=True)
    out["ens"] = {"acc": acc_ens}

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "latent": latent.detach().cpu(), "delta": delta.detach().cpu(),
        "lora": {k: v.detach().cpu() for k, v in llm.state_dict().items() if "lora_" in k},
        "lora_r": args.lora_r, "n_thought": args.n_thought, "rounds": args.rounds,
        "eval": out, "args": vars(args),
    }, args.out)
    Path(str(args.out) + ".preds.json").write_text(
        json.dumps({"test": rows, "eval": out}, ensure_ascii=False), encoding="utf-8")
    print(f"[done] -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
