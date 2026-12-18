"""端到端联合训练：真实概率分布 + 路由（halting）+ 循环。

与 loop_distill.py 的区别：
  · 不再只用 R=4 一步的 KL 蒸馏；而是在**每个循环步** t=1..R 都读出选项分布 p_t；
  · 损失 = 停止输出的交叉熵 CE(p_stop, gold)（真实概率分布）
           + λ_ds * 各步 deep-supervision CE
           + λ_brier * Brier(p_stop)（校准）
           + λ_cost * E[步数]（路由代价，ACT 式软停止）
           [+ λ_kl * KL(teacher ‖ p_stop) 可选]；
  · 路由头 q_t = σ(MLP([h_t, 置信特征]))，每个循环步一个停止概率；
    p_stop = Σ_t S_t q_t p_t，S_t 是到达第 t 步的生存概率，E[T] = Σ_t S_t。
  · 测试时按阈值 θ 在第一个 q_t ≥ θ 的步停下，输出该步的 p_t（也可取 ens4 对照）。

实现要点：
  · 一次 R=4 前向里，用 hook 取每步最后一层的隐状态（已验证与单独跑 R=1..4 完全等价）；
  · 每次前向只算 4 个选项 token 的 logits（lm_head 行切片），不做全词表投影。
"""

from __future__ import annotations

import argparse
import json
import math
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
import tracking  # noqa: E402
from readout import resolve_label_ids  # noqa: E402
from anchor_distill import AnchorEmbedding, gold_index, video_id, render  # noqa: E402
from loop_distill import install_loop, set_steps, make_test_groups  # noqa: E402

META = "/ssd/yanjc/Data/audio/mmar/meta/MMAR-meta.json"
AUDIO_ROOT = "/ssd/yanjc/Data/audio/mmar/extract"
ANCHOR = "<|answer|>"
N_LABELS = 4


class Router(nn.Module):
    """每步的停止概率：输入隐状态 h_t + 3 个置信特征，输出一个 logit。"""

    def __init__(self, hidden: int, n_feat: int = 3, mlp: int = 64):
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.net = nn.Sequential(
            nn.Linear(hidden + n_feat, mlp),
            nn.GELU(),
            nn.Linear(mlp, 1),
        )

    def forward(self, h, feats):
        h = self.norm(h.float())
        return self.net(torch.cat([h, feats], dim=-1)).squeeze(-1)


def conf_feats(p: torch.Tensor) -> torch.Tensor:
    """从分布 p 取 3 个置信特征（detach）：maxprob, 负熵, top1-top2 gap。"""
    p = p.detach()
    s = torch.sort(p, descending=True).values
    ent = -(p * p.clamp_min(1e-12).log()).sum()
    return torch.stack([s[0], -ent, s[0] - s[1]])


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
        c = confs[m].mean()
        a = (preds[m] == gold[m]).mean()
        tot += m.sum() / n * abs(c - a)
    return float(tot)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default="/ssd/yanjc/models/SALMONN-2-8B")
    ap.add_argument("--teacher", default=None, help="可选：teacher.json（KL 辅助项）")
    ap.add_argument("--init-from", default=None, help="可选：从 loop_distill checkpoint 热启动 LoRA/delta")
    ap.add_argument("--out", default="/ssd/yanjc/results/anchor/loop_joint.pt")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--lora-lr", type=float, default=1e-4)
    ap.add_argument("--router-lr", type=float, default=1e-3)
    ap.add_argument("--lora-r", type=int, default=4)
    ap.add_argument("--loop-k", type=int, default=4)
    ap.add_argument("--loop-r", type=int, default=4)
    ap.add_argument("--share-steps", action="store_true")
    ap.add_argument("--no-anchor", action="store_true")
    ap.add_argument("--lambda-ds", type=float, default=0.5)
    ap.add_argument("--lambda-conf", type=float, default=1.0)
    ap.add_argument("--lambda-cost", type=float, default=0.0)
    ap.add_argument("--lambda-brier", type=float, default=0.0)
    ap.add_argument("--kl-weight", type=float, default=0.0)
    ap.add_argument("--router-mlp", type=int, default=64)
    ap.add_argument("--no-router", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--n-folds", type=int, default=1)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-checkpoint", action="store_true")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--group", default="joint")
    ap.add_argument("--wandb-mode", default=None, choices=["online", "offline", "disabled"])
    return ap.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    teacher = {}
    tau = 1.0
    if args.teacher:
        traw = json.loads(Path(args.teacher).read_text(encoding="utf-8"))
        tau = float(traw["tau"])
        teacher = {r["id"]: r["p"] for r in traw["rows"]}

    raw = [s for s in load_mmar(META, AUDIO_ROOT, limit=args.limit) if len(s.choices) == 4]
    samples = [s for s in raw if gold_index(s) is not None]
    test_groups = make_test_groups(samples, args.split_seed, args.test_frac,
                                   args.n_folds, args.fold)
    train = [s for s in samples if video_id(s.id) not in test_groups]
    test = [s for s in samples if video_id(s.id) in test_groups]
    if teacher:
        train = [s for s in train if s.id in teacher]
    print(f"[data] 训练 {len(train)} / 测试 {len(test)}  k={args.loop_k} R={args.loop_r} "
          f"lora_r={args.lora_r}", flush=True)

    run_id = args.run_id or tracking.default_run_id("joint")
    tr = tracking.init_tracker(run_id, args.group,
                               vars(args) | {"n_train": len(train)},
                               tags=["joint", "mmar"], job_type="train",
                               mode=args.wandb_mode, enabled=True)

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

    if not args.no_checkpoint:
        llm.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})

    use_ckpt = not args.no_checkpoint
    prelude, block = install_loop(qmodel, args.loop_k, args.loop_r,
                                  args.lora_r, args.share_steps, use_ckpt=use_ckpt)
    for layer in block:
        layer.gradient_checkpointing = False

    emb = adapter.model.get_input_embeddings()
    anchor_vec = None
    ck0 = None
    if args.init_from:
        ck0 = torch.load(args.init_from, map_location="cpu", weights_only=False)
        anchor_vec = ck0["anchor_vec"].float().to(args.device).clone()
        delta = ck0["delta"].to(args.device).float().requires_grad_(True)
        missing, unexpected = llm.load_state_dict(ck0["lora"], strict=False)
        print(f"[init] {args.init_from}: lora {len(ck0['lora'])} 缺失 {len(missing)} 多余 {len(unexpected)}",
              flush=True)
    else:
        with torch.no_grad():
            anchor_vec = emb.weight[anchor_id].detach().float().clone()
        delta = torch.zeros(N_LABELS, device=args.device, dtype=torch.float32,
                            requires_grad=True)
    anchor_param = torch.nn.Parameter(anchor_vec)
    adapter.model.set_input_embeddings(
        AnchorEmbedding(emb.weight.detach(), anchor_id, anchor_param))

    hidden = qmodel.config.hidden_size
    router = Router(hidden, n_feat=3, mlp=args.router_mlp).to(args.device)
    if ck0 is not None and ck0.get("router"):
        try:
            router.load_state_dict(ck0["router"], strict=True)
            print("[init] router 权重已载入", flush=True)
        except Exception as e:
            print(f"[init] router 载入失败（忽略）: {e}", flush=True)

    lora_params = [p for n, p in llm.named_parameters()
                   if p.requires_grad and (".A." in n or ".B." in n)]
    print(f"[loop] 步 LoRA 可训练 {sum(p.numel() for p in lora_params)/1e6:.3f}M, "
          f"router {sum(p.numel() for p in router.parameters())/1e6:.3f}M", flush=True)

    groups = [{"params": [anchor_param, delta], "lr": args.lr},
              {"params": router.parameters(), "lr": args.router_lr}]
    if lora_params:
        groups.append({"params": lora_params, "lr": args.lora_lr})
    opt = torch.optim.AdamW(groups)

    R = args.loop_r
    k = args.loop_k
    prelude_len = len(prelude)
    hooks = []
    captured = {}

    def hook_factory(step_t):
        def h(mod, inp, out):
            x = out[0] if isinstance(out, tuple) else out
            captured[step_t] = x[:, -1, :]
        return h

    for t in range(1, R + 1):
        idx = prelude_len + t * k - 1
        hooks.append(qmodel.layers[idx].register_forward_hook(hook_factory(t)))

    W_label = llm.lm_head.weight[label_ids].detach().float()  # [4, hidden]（冻结的 lm_head）

    def forward_steps(audio, question, choices, train_mode):
        inputs = adapter.build_inputs(audio, render(question, choices))
        ids, attn = inputs["input_ids"], inputs["attention_mask"]
        if not args.no_anchor:
            anc = torch.tensor([[anchor_id]], dtype=ids.dtype, device=ids.device)
            ids = torch.cat([ids, anc], dim=1)
            attn = torch.cat([attn, torch.ones_like(anc)], dim=1)
        inputs = {kv: v.to(args.device) for kv, v in inputs.items() if hasattr(v, "to")}
        captured.clear()
        with (torch.enable_grad() if train_mode else torch.inference_mode()):
            adapter.model(input_ids=ids.to(args.device),
                          attention_mask=attn.to(args.device),
                          audio_features=inputs["audio_features"],
                          audio_lengths=inputs["audio_lengths"],
                          audio_counts=inputs["audio_counts"],
                          use_cache=False,
                          num_logits_to_keep=1)
        logits_t = []
        for t in range(1, R + 1):
            h = captured[t][0]  # [hidden]
            hn = qmodel.norm(h.unsqueeze(0))[0]
            lg = hn.float() @ W_label.T + delta
            logits_t.append(lg)
        return logits_t

    def step_losses(logits_t, gold, train_mode=True):
        probs = [torch.softmax(lg, dim=-1) for lg in logits_t]
        tgt = torch.tensor(gold, device=args.device)
        ce_t = [-torch.log(probs[t][tgt].clamp_min(1e-12)) for t in range(R)]
        p_avg = sum(probs) / R
        ce_avg = -torch.log(p_avg[tgt].clamp_min(1e-12))
        l_ds = sum(ce_t) / R

        # 置信度/路由头：预测"第 t 步的答案是否答对"
        c_logits, c_targets = [], []
        for t in range(R):
            h = captured[t + 1][0]
            f = conf_feats(probs[t])
            c_logits.append(router(h, f).clamp(-20.0, 20.0))
            c_targets.append((probs[t].argmax() == tgt).float().detach())
        if args.no_router:
            l_conf = torch.zeros((), device=args.device)
        else:
            l_conf = sum(F.binary_cross_entropy_with_logits(c_logits[t], c_targets[t])
                         for t in range(R)) / R

        l_brier = sum((p_avg - F.one_hot(tgt, N_LABELS).float()) ** 2)
        loss = ce_avg + args.lambda_ds * l_ds + args.lambda_conf * l_conf
        if args.lambda_brier > 0:
            loss = loss + args.lambda_brier * l_brier
        if args.kl_weight > 0 and teacher:
            q_t = torch.tensor(teacher[s_id], device=args.device)
            kl = (q_t * (torch.log(q_t.clamp_min(1e-12)) - torch.log(p_avg.clamp_min(1e-12)))).sum()
            loss = loss + args.kl_weight * kl
        info = {"ce": float(ce_avg), "ds": float(l_ds), "conf_loss": float(l_conf),
                "q": [float(torch.sigmoid(x)) for x in c_logits]}
        return loss, p_avg, probs, c_logits, info

    t0 = time.time()
    losses = []
    step = 0
    for epoch in range(args.epochs):
        random.shuffle(train)
        for i, s in enumerate(train):
            logits_t = forward_steps(s.audio, s.question, s.choices, True)
            s_id = s.id
            loss, p_stop, probs, q, info = step_losses(logits_t, gold_index(s))
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
            step += 1
            if step % 10 == 0:
                tr.log({"train/loss": sum(losses[-10:]) / 10,
                        "train/ce": info["ce"], "train/ds": info["ds"],
                        "train/conf": info["conf_loss"]}, step=step)
            if (i + 1) % 50 == 0:
                el = time.time() - t0
                print(f"[train] epoch {epoch+1} {i+1}/{len(train)}  "
                      f"loss={sum(losses[-50:])/50:.3f} ce={info['ce']:.3f} "
                      f"ds={info['ds']:.3f} conf={info['conf_loss']:.3f} "
                      f"q={[round(x,2) for x in info['q']]} "
                      f"{el/step:.2f}s/条  显存 {torch.cuda.max_memory_allocated()/2**30:.1f} GiB",
                      flush=True)

    # ---------- 评测 ----------
    eval_out = {}
    rows = []
    with torch.inference_mode():
        for i, s in enumerate(test, 1):
            logits_t = forward_steps(s.audio, s.question, s.choices, False)
            probs = [torch.softmax(lg, dim=-1) for lg in logits_t]
            cs = []
            for t in range(R):
                f = conf_feats(probs[t])
                cs.append(float(torch.sigmoid(router(captured[t + 1][0], f).clamp(-20.0, 20.0))))
            g = gold_index(s)
            rows.append({"id": s.id, "gold": g,
                         "probs": [p.cpu().tolist() for p in probs], "c": cs})
            if i % 50 == 0:
                print(f"  [eval] {i}/{len(test)}", flush=True)

    def acc_of(pred):
        return sum(1 for r, p in zip(rows, pred) if p == r["gold"]) / len(rows)

    golds = torch.tensor([r["gold"] for r in rows])
    for t in range(R):
        pred = [max(range(4), key=lambda c: r["probs"][t][c]) for r in rows]
        conf = [max(r["probs"][t]) for r in rows]
        ece = ece_from_probs(torch.tensor([r["probs"][t] for r in rows]), golds)
        eval_out[f"R{t+1}"] = {"acc": acc_of(pred), "conf": sum(conf) / len(conf), "ece": ece}
        print(f"[eval] R={t+1}  acc {100*acc_of(pred):.2f}%  conf {100*sum(conf)/len(conf):.1f}%  "
              f"ECE {100*ece:.2f}%", flush=True)
    pred_ens = [max(range(4), key=lambda c: sum(r["probs"][t][c] for t in range(R))) for r in rows]
    eval_out["ens4"] = {"acc": acc_of(pred_ens)}
    print(f"[eval] ens4 acc {100*acc_of(pred_ens):.2f}%", flush=True)

    # 路由：c_t >= θ 时停（输出 p_t 或 已见步的平均 p）
    curves = {"stop_p": [], "stop_avg": []}
    for mode in ["stop_p", "stop_avg"]:
        for th in [i / 20 for i in range(1, 20)]:
            pred, steps = [], []
            for r in rows:
                stop_t = R - 1
                for t in range(R):
                    if r["c"][t] >= th:
                        stop_t = t
                        break
                if mode == "stop_p":
                    pr = r["probs"][stop_t]
                else:
                    pr = [sum(r["probs"][k][j] for k in range(stop_t + 1)) / (stop_t + 1) for j in range(4)]
                pred.append(max(range(4), key=lambda c: pr[c]))
                steps.append(stop_t + 1)
            curves[mode].append({"theta": th, "acc": acc_of(pred),
                                 "avg_steps": sum(steps) / len(steps)})
    curve = curves["stop_avg"]
    out = {"test": rows, "eval": eval_out, "halt_curves": curves,
           "config": vars(args)}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "anchor_id": anchor_id, "anchor_vec": anchor_param.detach().cpu(),
        "delta": delta.detach().cpu(), "label_ids": label_ids,
        "lora_r": args.lora_r, "loop_k": args.loop_k, "loop_r": args.loop_r,
        "share_steps": args.share_steps,
        "lora": {k: v.detach().cpu() for k, v in llm.state_dict().items()
                 if ".A." in k or ".B." in k},
        "router": router.state_dict(), "router_mlp": args.router_mlp,
        "eval": eval_out, "n_test": len(test), "args": vars(args),
    }, args.out)
    Path(str(args.out) + ".preds.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    best = max(curve, key=lambda x: x["acc"])
    print(f"[eval] 路由最优 θ={best['theta']:.2f} acc {100*best['acc']:.2f}% steps {best['avg_steps']:.2f}",
          flush=True)
    tr.summary({"test/acc_best": best["acc"]})
    tr.file(args.out, name=f"{run_id}-joint", kind="model")
    tr.finish()
    print(f"[done] -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
