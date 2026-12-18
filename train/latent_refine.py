"""隐空间思考（latent refinement）：在冻结主干的末位隐状态上迭代精炼。

思路：主干（SALMONN-2）只做一次前向得到末位隐状态 h_0（4096 维，post-norm）。
训练一个小模块在隐空间里反复更新：
    x_{t+1} = x_t + f(x_t),   t = 0..R-1
    logits_t = x_t @ W_label^T + delta
损失 = CE(概率平均分布) + λ_ds * mean_t CE(p_t)（每步 deep supervision）。
5 折 CV（与 loop/joint 完全相同的 video_id 折），只训练小模块，不碰 8B 主干。

与 looped transformer 的区别：不重复大模型层，而是在表示空间做"隐空间思考"；
用来检验末位表示里是否还有可被迭代计算挖出的 headroom。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))

MODEL_DIR = "/ssd/yanjc/models/SALMONN-2-8B"
SHARD = "/ssd/yanjc/models/SALMONN-2-8B/model-00004-of-00004.safetensors"


class Refine(nn.Module):
    def __init__(self, hidden=4096, d=256, R=4, per_step=False, init_gate=0.0):
        super().__init__()
        self.R = R
        self.per_step = per_step
        self.norms = nn.ModuleDict({str(t): nn.LayerNorm(hidden) for t in range(R)})
        self.mlps = nn.ModuleDict({
            str(t): nn.Sequential(nn.Linear(hidden, d), nn.GELU(), nn.Linear(d, hidden))
            for t in range(R if per_step else 1)
        })
        self.gates = nn.Parameter(torch.full((R,), init_gate))

    def forward(self, x0):
        xs = [x0]
        x = x0
        for t in range(self.R):
            key = str(t) if self.per_step else "0"
            dx = self.mlps[key](self.norms[str(t)](x))
            x = x + self.gates[t] * dx
            xs.append(x)
        return xs[1:]  # x_1..x_R


def load_label_ids():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    ids = []
    for ch in "ABCD":
        t = tok.encode(ch, add_special_tokens=False)
        assert len(t) == 1, (ch, t)
        ids.append(t[0])
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", default="/ssd/yanjc/results/anchor/base_hidden.pt")
    ap.add_argument("--out", default="/ssd/yanjc/results/anchor/latent_refine.json")
    ap.add_argument("--save", default="/ssd/yanjc/results/anchor/latent_refine.pt")
    ap.add_argument("--R", type=int, default=4)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lambda-ds", type=float, default=0.5)
    ap.add_argument("--per-step", action="store_true")
    ap.add_argument("--init-gate", type=float, default=0.0)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    dev = args.device

    d = torch.load(args.hidden, map_location="cpu", weights_only=False)
    rows = d["rows"]
    n = len(rows)
    gold = torch.tensor([r["gold"] for r in rows], dtype=torch.long, device=dev)
    fold = torch.tensor([r["fold"] for r in rows], dtype=torch.long, device=dev)
    H = torch.stack([r["h"].float() for r in rows]).to(dev)   # [n, 4096]
    probs0 = torch.stack([torch.tensor(r["probs"]) for r in rows]).to(dev)

    from safetensors.torch import safe_open
    with safe_open(SHARD, framework="pt", device="cpu") as f:
        W_full = f.get_tensor("base_llm.lm_head.weight")
    label_ids = load_label_ids()
    W = W_full[label_ids].float().to(dev)  # [4, 4096]
    # 验证：h @ W^T 应重建 base probs
    logits0 = H @ W.T
    p0 = torch.softmax(logits0, dim=-1)
    print(f"[check] n={n} base acc {100*(p0.argmax(1)==gold).float().mean():.2f}%  "
          f"max|p0 - saved|={(p0-probs0).abs().max():.4f}", flush=True)

    def run_fold(f, verbose=False):
        tr = (fold != f)
        te = (fold == f)
        torch.manual_seed(args.seed)
        model = Refine(H.shape[1], d=args.d, R=args.R, per_step=args.per_step,
                       init_gate=args.init_gate).to(dev)
        delta = nn.Parameter(torch.zeros(4, device=dev))
        opt = torch.optim.AdamW(list(model.parameters()) + [delta], lr=args.lr, weight_decay=args.wd)
        Htr, ytr = H[tr], gold[tr]
        for ep in range(args.epochs):
            model.train()
            perm = torch.randperm(Htr.shape[0], device=dev)
            bs = 128
            for i in range(0, len(perm), bs):
                idx = perm[i:i + bs]
                xs = model(Htr[idx])
                probs = [torch.softmax(x @ W.T + delta, dim=-1) for x in xs]
                p_avg = sum(probs) / len(probs)
                ce_avg = -torch.log(p_avg[torch.arange(len(idx), device=dev), ytr[idx]].clamp_min(1e-12)).mean()
                ce_t = sum(-torch.log(p[torch.arange(len(idx), device=dev), ytr[idx]].clamp_min(1e-12)).mean()
                           for p in probs) / len(probs)
                loss = ce_avg + args.lambda_ds * ce_t
                opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.inference_mode():
            xs = model(H[te])
            probs = [torch.softmax(x @ W.T + delta, dim=-1) for x in xs]
            p_avg = sum(probs) / len(probs)
            accs = [float((p.argmax(1) == gold[te]).float().mean()) for p in probs]
            acc_avg = float((p_avg.argmax(1) == gold[te]).float().mean())
            acc_base = float((probs0[te].argmax(1) == gold[te]).float().mean())
        if verbose:
            print(f"  fold {f}: base {100*acc_base:.1f}%  " +
                  " ".join(f"R{t+1} {100*a:.1f}%" for t, a in enumerate(accs)) +
                  f"  avg {100*acc_avg:.1f}%", flush=True)
        return {"fold": f, "n": int(te.sum()), "acc_base": acc_base,
                "acc_steps": accs, "acc_avg": acc_avg}

    res = []
    for f in range(5):
        res.append(run_fold(f, verbose=True))
    # 汇总 OOF
    n_tot = sum(r["n"] for r in res)
    base = sum(r["acc_base"] * r["n"] for r in res) / n_tot
    avg = sum(r["acc_avg"] * r["n"] for r in res) / n_tot
    steps = [sum(r["acc_steps"][t] * r["n"] for r in res) / n_tot for t in range(args.R)]
    print(f"\n== OOF n={n_tot} ==")
    print(f"  base {100*base:.2f}%  " + "  ".join(f"R{t+1} {100*a:.2f}%" for t, a in enumerate(steps)) +
          f"  ens {100*avg:.2f}%")
    out = {"config": vars(args), "folds": res, "oof": {"base": base, "steps": steps, "avg": avg}}
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] -> {args.out}")


if __name__ == "__main__":
    main()
