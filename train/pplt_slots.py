"""PPLT 式并行隐空间思考（slot tokens + 选择头）：一次 prefill 内并行思考。

做法：
  · 题面嵌入之后、锚点 `<|answer|>` 之前插入 K 个可训练的 slot 嵌入；
  · 单次前向（不是多轮循环），因果注意力使锚点位置能读到全部 slot；
  · 选择头（query=锚点隐状态，key/value=K 个 slot 隐状态）加权汇聚 h_sel，
    h_final = h_anchor + h_sel（输出投影零初始化，起点等价于普通锚点模型）；
  · 读出 h_final @ lm_head[label_ids].T + delta；
  · 训练 slot 嵌入 + 选择头 + anchor_vec + delta + LoRA(q_proj)，单阶段金标 CE。

对照：base(无锚点蒸馏) 62.81% / loop R1 61.08% / ens4 62.56%。
消融：--n-slots 0/1/2/4/8；--sel-mode learned / last / mean；--lambda-teacher 可选蒸馏。

用法（冒烟）：
  CUDA_VISIBLE_DEVICES=3 python train/pplt_slots.py --limit 120 --epochs 1 \
    --n-folds 5 --fold 0 --out /tmp/pplt_smoke.pt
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
from anchor_distill import ANCHOR, gold_index, video_id, render  # noqa: E402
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


class SelectionHead(nn.Module):
    """query=锚点隐状态，key/value=slot 隐状态，残差汇聚（轻量：避免大线性层初值跳变）。"""

    def __init__(self, hidden, mode):
        super().__init__()
        self.mode = mode
        self.norm_q = nn.LayerNorm(hidden)
        self.norm_k = nn.LayerNorm(hidden)
        self.log_temp = nn.Parameter(torch.zeros(1))
        self.bias = nn.Parameter(torch.zeros(64))   # 最多支持 K<=64
        self.alpha = nn.Parameter(torch.tensor(0.1))  # 残差门控，非零以便梯度传到 slot
        self.scale = hidden ** -0.5

    def forward(self, h_anchor, h_slots):
        hq = self.norm_q(h_anchor)
        hk = self.norm_k(h_slots)
        K = hk.shape[0]
        if self.mode == "mean":
            h_sel = hk.mean(0)
        elif self.mode == "last":
            h_sel = hk[-1]
        else:
            score = (hk @ hq) * self.scale * torch.exp(self.log_temp) + self.bias[:K]
            attn = torch.softmax(score, dim=0)
            h_sel = attn @ hk
        return h_anchor + self.alpha * h_sel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default="/ssd/yanjc/models/SALMONN-2-8B")
    ap.add_argument("--out", default="/ssd/yanjc/results/anchor/pplt.pt")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--n-slots", type=int, default=4)
    ap.add_argument("--sel-mode", default="learned", choices=["learned", "last", "mean", "none"])
    ap.add_argument("--lora-r", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-3)        # slots / head / anchor / delta
    ap.add_argument("--lora-lr", type=float, default=1e-4)
    ap.add_argument("--lambda-teacher", type=float, default=0.0)
    ap.add_argument("--teacher", default="/ssd/yanjc/results/anchor/teacher_all.json")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--n-folds", type=int, default=1)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--init-from", default=None)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    raw = [s for s in load_mmar(META, AUDIO_ROOT, limit=args.limit) if len(s.choices) == 4]
    samples = [s for s in raw if gold_index(s) is not None]
    tg = make_test_groups(samples, args.split_seed, args.test_frac, args.n_folds, args.fold)
    train = [s for s in samples if video_id(s.id) not in tg]
    test = [s for s in samples if video_id(s.id) in tg]
    print(f"[data] 训练 {len(train)} / 测试 {len(test)}  K={args.n_slots} mode={args.sel_mode}",
          flush=True)

    teacher, teacher_tau = None, 1.0
    if args.lambda_teacher > 0:
        raw_t = json.loads(Path(args.teacher).read_text())
        teacher_tau = float(raw_t.get("tau", 1.0))
        rows_t = raw_t["rows"] if isinstance(raw_t, dict) else raw_t
        teacher = {r["id"]: r["p"] for r in rows_t}
        print(f"[teacher] {len(teacher)} 题 τ={teacher_tau:.2f}", flush=True)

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
    # 笔记：peft 包装后 adapter.model.base_llm 的 forward 返回 (hidden, logits) 等，
    # 这里直接调用内部 qmodel，绕开 lm_head 以便自定义读出。
    from peft import LoraConfig, get_peft_model
    cfg = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r,
                     target_modules=["q_proj"], bias="none",
                     task_type="CAUSAL_LM")
    adapter.model.base_llm = get_peft_model(adapter.model.base_llm, cfg)
    llm = adapter.model.base_llm
    base_lm = llm.base_model.model
    qmodel = base_lm.model
    base_lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    try:
        llm.enable_input_require_grads()
    except Exception:
        pass

    hidden = qmodel.config.hidden_size
    anchor_vec = nn.Parameter(torch.zeros(hidden, device=args.device))
    delta = nn.Parameter(torch.zeros(N_LABELS, device=args.device))
    slots = nn.Parameter(torch.randn(max(args.n_slots, 1), hidden, device=args.device) * 0.02)
    head = SelectionHead(hidden, args.sel_mode).to(args.device).float()

    if args.init_from:
        ck0 = torch.load(args.init_from, map_location="cpu", weights_only=False)
        with torch.no_grad():
            anchor_vec.copy_(ck0["anchor_vec"].float().to(args.device))
            delta.copy_(ck0["delta"].float().to(args.device))
            if "slots" in ck0 and ck0["slots"].shape[0] == slots.shape[0]:
                slots.copy_(ck0["slots"].float().to(args.device))
            if "head" in ck0:
                head.load_state_dict(ck0["head"])
        missing, unexpected = llm.load_state_dict(ck0["lora"], strict=False)
        print(f"[init] {args.init_from}: missing {len(missing)} unexpected {len(unexpected)}", flush=True)
    else:
        with torch.no_grad():
            anchor_vec.copy_(base_lm.model.embed_tokens.weight[anchor_id].float())

    W_label = base_lm.lm_head.weight[label_ids].detach().float()

    captured = {}

    def hook(mod, inp, out):
        captured["h"] = out.last_hidden_state

    handle = qmodel.register_forward_hook(hook)

    def forward_one(audio, question, choices, train_mode):
        inputs = adapter.build_inputs(audio, render(question, choices))
        ids, attn = inputs["input_ids"].to(args.device), inputs["attention_mask"].to(args.device)
        inp = {k: v.to(args.device) for k, v in inputs.items() if hasattr(v, "to")}
        with (torch.enable_grad() if train_mode else torch.inference_mode()):
            prepared = adapter.model.prepare_multimodal_inputs(
                ids, attn, inp["audio_features"], inp["audio_lengths"], inp["audio_counts"])
            emb0, exp_mask = prepared[0], prepared[1]
            K = args.n_slots
            parts = [emb0]
            if K > 0:
                parts.append(slots.to(emb0.dtype).unsqueeze(0).expand(1, K, hidden))
            parts.append(anchor_vec.to(emb0.dtype).view(1, 1, hidden))
            cur = torch.cat(parts, dim=1)
            mask = torch.cat(
                [exp_mask, torch.ones(1, K + 1, dtype=exp_mask.dtype, device=args.device)], dim=1)
            captured.clear()
            # 用 llm（peft 模型）走 forward，hooks 仍挂在 qmodel 上
            llm(inputs_embeds=cur, attention_mask=mask, use_cache=False)
            h_tail = captured["h"][0, -K - 1:, :].float()   # [K+1, D]
            h_anchor = h_tail[-1]
            if K > 0 and args.sel_mode != "none":
                h_final = head(h_anchor, h_tail[:K])
            else:
                h_final = h_anchor
            lg = h_final @ W_label.T + delta
        return lg

    params = [slots, anchor_vec, delta] + list(head.parameters())
    if args.n_slots == 0:
        params = [anchor_vec, delta] + list(head.parameters())
    opt = torch.optim.AdamW([
        {"params": params, "lr": args.lr},
        {"params": [p for n, p in llm.named_parameters() if p.requires_grad and "lora_" in n],
         "lr": args.lora_lr},
    ])

    t0 = time.time()
    losses = []
    step = 0
    for ep in range(args.epochs):
        random.shuffle(train)
        for i, s in enumerate(train, 1):
            lg = forward_one(s.audio, s.question, s.choices, True)
            g = gold_index(s)
            tgt = torch.tensor(g, device=args.device)
            p = torch.softmax(lg, dim=-1)
            loss = -torch.log(p[tgt].clamp_min(1e-12))
            if teacher is not None and s.id in teacher:
                pt = torch.tensor(teacher[s.id], device=args.device, dtype=torch.float32)
                logp = torch.log_softmax(lg / teacher_tau, dim=-1)
                loss = loss + args.lambda_teacher * (pt * (torch.log(pt.clamp_min(1e-12)) - logp)).sum()
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(float(loss.item())); step += 1
            if i % 50 == 0:
                print(f"[train] ep {ep+1} {i}/{len(train)} loss={sum(losses[-50:])/50:.3f} "
                      f"{(time.time()-t0)/step:.2f}s/条 "
                      f"显存 {torch.cuda.max_memory_allocated()/2**30:.1f} GiB", flush=True)

    rows = []
    with torch.inference_mode():
        for s in test:
            lg = forward_one(s.audio, s.question, s.choices, False)
            rows.append({"id": s.id, "gold": gold_index(s),
                         "probs": torch.softmax(lg, -1).cpu().tolist()})
    gold = torch.tensor([r["gold"] for r in rows])
    probs = torch.tensor([r["probs"] for r in rows])
    pred = probs.argmax(-1)
    acc = float((pred == gold).float().mean())
    ece = ece_from_probs(probs, gold)
    print(f"[eval] acc {100*acc:.2f}%  ECE {100*ece:.2f}%", flush=True)
    out = {"acc": acc, "ece": ece}

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "slots": slots.detach().cpu(), "anchor_vec": anchor_vec.detach().cpu(),
        "delta": delta.detach().cpu(), "head": {k: v.detach().cpu() for k, v in head.state_dict().items()},
        "lora": {k: v.detach().cpu() for k, v in llm.state_dict().items() if "lora_" in k},
        "lora_r": args.lora_r, "n_slots": args.n_slots, "sel_mode": args.sel_mode,
        "eval": out, "args": vars(args),
    }, args.out)
    Path(str(args.out) + ".preds.json").write_text(
        json.dumps({"test": rows, "eval": out}, ensure_ascii=False), encoding="utf-8")
    print(f"[done] -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
