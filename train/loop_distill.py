"""阶段 1：可训练的循环（looped transformer）决策蒸馏。

阶段 0（eval/probes/probe_loop.py）证明：对预训练好的 SALMONN 直接循环最后 k 层会严重
掉点（58.5% → 25–42%）。本脚本让循环在训练里学出来：

  · 选 Qwen3 最后 k 层作为共享 recurrent block，沿深度重复 R 次；
  · 每个循环步有独立的 LoRA（step-specific LoRA，只挂在 q_proj），打破各步的对称性；
  · 其余部分冻结（prelude 层 + audio encoder）；
  · 损失沿用 anchor_distill：KL(标定 teacher ‖ 学生读出)，带 <|answer|> 锚点。

与 anchor_distill 的差别只有"循环"这一项：
    layers = layers[:36-k] + [StepLayer(block, t) for t in range(R) for block in 最后 k 层]

用法：
  CUDA_VISIBLE_DEVICES=5 python train/loop_distill.py \
      --loop-k 4 --loop-r 4 --lora-r 4 --epochs 6 \
      --out /ssd/yanjc/results/anchor/loop_k4_r4.pt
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

META = "/ssd/yanjc/Data/audio/mmar/meta/MMAR-meta.json"
AUDIO_ROOT = "/ssd/yanjc/Data/audio/mmar/extract"
ANCHOR = "<|answer|>"
N_LABELS = 4


class StepLoRALinear(nn.Module):
    """包住冻结的 q_proj；每个循环步 t 有自己的 (A_t, B_t)。

    B 初始化为 0，所以一开始增量为 0（与 PEFT LoRA 的初始化一致），模型仍等价于未循环。
    """

    def __init__(self, base: nn.Linear, rank: int, n_steps: int):
        super().__init__()
        self.base = base
        for p in base.parameters():
            p.requires_grad_(False)
        self.rank = rank
        self.scale = 2.0 / rank  # alpha = 2r，同 anchor_distill
        out_f, in_f = base.weight.shape
        dev, dt = base.weight.device, base.weight.dtype
        self.A = nn.ParameterList(
            [nn.Parameter(torch.empty(rank, in_f, device=dev, dtype=dt)) for _ in range(n_steps)]
        )
        self.B = nn.ParameterList(
            [nn.Parameter(torch.zeros(out_f, rank, device=dev, dtype=dt)) for _ in range(n_steps)]
        )
        for a in self.A:
            nn.init.kaiming_uniform_(a, a=math.sqrt(5))
        self.step = 0

    def forward(self, x):
        y = self.base(x)
        A, B = self.A[self.step], self.B[self.step]
        return y + F.linear(F.linear(x, A), B) * self.scale


class StepLayer(nn.Module):
    """在循环步 t 上执行原始 decoder layer；进入前把 layer 内的 step LoRA 切到 t。

    梯度检查点把 step 作为**显式参数**传进被 checkpoint 的函数（`_run`），这样重算时
    拿到的仍是这一步的 step，不会读到模块上残留的别的步的状态。
    循环块自己的 layer.gradient_checkpointing 必须关掉，避免与这里的 checkpoint 嵌套。
    """

    def __init__(self, layer: nn.Module, step: int, use_ckpt: bool = False):
        super().__init__()
        self.layer = layer
        self.step = step
        self.use_ckpt = use_ckpt
        self.attention_type = getattr(layer, "attention_type", "full_attention")

    def _run(self, hidden_states, step, **kwargs):
        for m in self.layer.modules():
            if isinstance(m, StepLoRALinear):
                m.step = step
        return self.layer(hidden_states, **kwargs)

    def forward(self, hidden_states, **kwargs):
        if self.use_ckpt and self.training and torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint
            return checkpoint(self._run, hidden_states, self.step,
                              use_reentrant=False, **kwargs)
        return self._run(hidden_states, self.step, **kwargs)


def make_test_groups(samples, split_seed: int, test_frac: float,
                     n_folds: int = 1, fold: int = 0) -> set:
    """按 video_id 分组切分。n_folds>1 时为第 fold 折（groups[fold::n_folds] 作为测试）。"""
    groups = sorted({video_id(s.id) for s in samples})
    split_rng = random.Random(split_seed)
    split_rng.shuffle(groups)
    if n_folds > 1:
        return set(groups[fold::n_folds])
    n_test = max(1, int(len(groups) * test_frac))
    return set(groups[:n_test])


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default="/ssd/yanjc/models/SALMONN-2-8B")
    ap.add_argument("--teacher", default="/ssd/yanjc/results/anchor/teacher.json")
    ap.add_argument("--out", default="/ssd/yanjc/results/anchor/loop_distill.pt")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=3e-3, help="锚点/标签增量的学习率")
    ap.add_argument("--lora-lr", type=float, default=1e-4, help="step LoRA 的学习率")
    ap.add_argument("--lora-r", type=int, default=4, help="每个循环步的 LoRA 秩")
    ap.add_argument("--loop-k", type=int, default=4, help="作为 recurrent block 的层数（取最后 k 层）")
    ap.add_argument("--loop-r", type=int, default=4, help="循环步数 R")
    ap.add_argument("--share-steps", action="store_true",
                    help="消融：所有步共用同一套 LoRA（不打破对称性）")
    ap.add_argument("--eval-rs", type=int, nargs="+", default=None,
                    help="评测时用哪些步数（默认 1..loop-r）")
    ap.add_argument("--no-anchor", action="store_true",
                    help="消融：不接 <|answer|>，直接在 assistant 轮末尾读 A–D")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--n-folds", type=int, default=1, help="K 折 CV；>1 时与 --fold 配合")
    ap.add_argument("--fold", type=int, default=0, help="第几折（0-based），测试组为 groups[fold::n_folds]")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-checkpoint", action="store_true")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--group", default="s1-loop")
    ap.add_argument("--wandb-mode", default=None, choices=["online", "offline", "disabled"])
    ap.add_argument("--world-size", type=int, default=1)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--master-port", type=int, default=29517)
    return ap.parse_args()


def install_loop(qmodel, k: int, r_total: int, lora_rank: int, share_steps: bool,
                 use_ckpt: bool = True):
    """把 Qwen3Model 的层列表换掉，返回 (prelude, block_layers)。"""
    layers = qmodel.layers
    L = len(layers)
    k = min(k, L)
    block = list(layers[L - k:])
    prelude = list(layers[: L - k])

    for layer in block:
        q = layer.self_attn.q_proj
        layer.self_attn.q_proj = StepLoRALinear(q, lora_rank, r_total)

    set_steps(qmodel, prelude, block, r_total, share_steps, use_ckpt)
    return prelude, block


def set_steps(qmodel, prelude, block, steps: int, share_steps: bool,
              use_ckpt: bool = True):
    wrapped = [StepLayer(layer, 0 if share_steps else t, use_ckpt=use_ckpt)
               for t in range(steps) for layer in block]
    qmodel.layers = nn.ModuleList(prelude + wrapped)
    qmodel.config.num_hidden_layers = len(prelude) + len(wrapped)


def main() -> None:
    args = parse_args()
    run_worker(args.rank, args.world_size, args)


def run_worker(rank: int, world_size: int, args) -> None:
    random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)

    if world_size > 1:
        import torch.distributed as dist
        dist.init_process_group(backend="gloo",
                                init_method=f"tcp://127.0.0.1:{args.master_port}",
                                rank=rank, world_size=world_size)
        print(f"[dist] rank {rank} gloo 就绪", flush=True)

    teacher_raw = json.loads(Path(args.teacher).read_text(encoding="utf-8"))
    tau = float(teacher_raw["tau"])
    teacher = {r["id"]: r["p"] for r in teacher_raw["rows"]}

    raw = [s for s in load_mmar(META, AUDIO_ROOT, limit=args.limit) if len(s.choices) == 4]
    samples = [s for s in raw if gold_index(s) is not None]
    test_groups = make_test_groups(samples, args.split_seed, args.test_frac,
                                   args.n_folds, args.fold)
    train = [s for s in samples if video_id(s.id) not in test_groups]
    test = [s for s in samples if video_id(s.id) in test_groups]
    train = [s for s in train if s.id in teacher]

    train_shard = train[rank::world_size]
    test_shard = test[rank::world_size]
    steps_per_epoch = len(train) // world_size if world_size > 1 else len(train)
    if rank == 0:
        print(f"[data] 训练 {len(train)} / 测试 {len(test)}  τ={tau:.2f}  "
              f"loop k={args.loop_k} R={args.loop_r} lora_r={args.lora_r}", flush=True)
    print(f"[data] rank {rank}: 训练 {len(train_shard)} / 测试 {len(test_shard)}", flush=True)

    run_id = args.run_id or tracking.default_run_id("loop")
    tr = tracking.init_tracker(run_id, args.group,
                               vars(args) | {"n_train": len(train), "tau": tau},
                               tags=["loop", "mmar"], job_type="train",
                               mode=args.wandb_mode, enabled=(rank == 0))

    print(f"[load] rank {rank} 加载模型", flush=True)
    adapter = Salmonn2Adapter(args.model_path, device=args.device, dtype="bfloat16")
    adapter.load()
    print(f"[load] rank {rank} 就绪", flush=True)

    tok = adapter.processor.tokenizer
    if ANCHOR not in tok.get_vocab():
        tok.add_special_tokens({"additional_special_tokens": [ANCHOR]})
        adapter.model.resize_token_embeddings(len(tok))
    anchor_id = tok.convert_tokens_to_ids(ANCHOR)
    label_ids = resolve_label_ids(tok, N_LABELS)

    for p in adapter.model.parameters():
        p.requires_grad_(False)

    llm = adapter.model.base_llm          # Qwen3ForCausalLM
    qmodel = llm.model                     # Qwen3Model

    if not args.no_checkpoint:
        llm.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
        print("[mem] 梯度检查点已开启", flush=True)

    use_ckpt = not args.no_checkpoint
    prelude, block = install_loop(qmodel, args.loop_k, args.loop_r,
                                  args.lora_r, args.share_steps, use_ckpt=use_ckpt)
    # 循环块由 StepLayer 自己用带 step 参数的 checkpoint 包（见 StepLayer），
    # 关掉 HF 那层默认 checkpoint，避免嵌套。
    for layer in block:
        layer.gradient_checkpointing = False

    emb = adapter.model.get_input_embeddings()
    with torch.no_grad():
        anchor_vec = emb.weight[anchor_id].detach().float().clone()
    anchor_param = torch.nn.Parameter(anchor_vec)
    adapter.model.set_input_embeddings(
        AnchorEmbedding(emb.weight.detach(), anchor_id, anchor_param))

    delta = torch.zeros(N_LABELS, device=args.device, dtype=torch.float32, requires_grad=True)

    lora_params = [p for n, p in llm.named_parameters()
                   if p.requires_grad and (".A." in n or ".B." in n)]
    n_loop = sum(p.numel() for p in lora_params)
    if rank == 0:
        print(f"[loop] step LoRA 可训练 {n_loop/1e6:.3f}M "
              f"({len(block)} 层 × {args.loop_r} 步, k={args.loop_k}, r={args.lora_r})",
              flush=True)

    groups_params = [{"params": [anchor_param, delta], "lr": args.lr}]
    if lora_params:
        groups_params.append({"params": lora_params, "lr": args.lora_lr})
    opt = torch.optim.AdamW(groups_params)

    def forward_logp(audio, question, choices, train_mode):
        inputs = adapter.build_inputs(audio, render(question, choices))
        ids, attn = inputs["input_ids"], inputs["attention_mask"]
        if not args.no_anchor:
            anc = torch.tensor([[anchor_id]], dtype=ids.dtype, device=ids.device)
            ids = torch.cat([ids, anc], dim=1)
            attn = torch.cat([attn, torch.ones_like(anc)], dim=1)
        inputs = {k: v.to(args.device) for k, v in inputs.items() if hasattr(v, "to")}
        with (torch.enable_grad() if train_mode else torch.inference_mode()):
            out = adapter.model(input_ids=ids.to(args.device),
                                attention_mask=attn.to(args.device),
                                audio_features=inputs["audio_features"],
                                audio_lengths=inputs["audio_lengths"],
                                audio_counts=inputs["audio_counts"],
                                use_cache=False,
                                num_logits_to_keep=1)
            sub = out.logits[0, -1, :][label_ids].float() + delta
            return torch.log_softmax(sub, dim=-1)

    def teacher_target(sample):
        p = torch.tensor(teacher[sample.id], dtype=torch.float32, device=args.device)
        logp = torch.log(p.clamp_min(1e-12)) / tau
        return torch.softmax(logp, dim=-1)

    t0 = time.time()
    losses = []
    step = 0
    for epoch in range(args.epochs):
        random.shuffle(train_shard)
        for i in range(steps_per_epoch):
            s = train_shard[i % len(train_shard)]
            logp = forward_logp(s.audio, s.question, s.choices, True)
            q = teacher_target(s)
            loss = (q * (torch.log(q.clamp_min(1e-12)) - logp)).sum()

            opt.zero_grad()
            loss.backward()
            if world_size > 1:
                for p in adapter.model.parameters():
                    if p.requires_grad and p.grad is not None:
                        g = p.grad.detach().cpu()
                        dist.all_reduce(g, op=dist.ReduceOp.SUM)
                        p.grad.copy_((g / world_size).to(p.grad.device))
                if delta.grad is not None:
                    g = delta.grad.detach().cpu()
                    dist.all_reduce(g, op=dist.ReduceOp.SUM)
                    delta.grad.copy_((g / world_size).to(delta.grad.device))
            opt.step()

            losses.append(float(loss.item()))
            step += 1
            if step % 10 == 0 and rank == 0:
                tr.log({"train/kl": sum(losses[-10:]) / 10}, step=step)
            if (i + 1) % 50 == 0 and rank == 0:
                el = time.time() - t0
                print(f"[train] epoch {epoch+1} {i+1}/{steps_per_epoch}  "
                      f"kl={sum(losses[-50:])/50:.4f}  {el/step:.2f}s/条  "
                      f"显存 {torch.cuda.max_memory_allocated()/2**30:.1f} GiB", flush=True)

    eval_rs = args.eval_rs if args.eval_rs else list(range(1, args.loop_r + 1))
    eval_out = {}
    for r_eval in eval_rs:
        set_steps(qmodel, prelude, block, r_eval, args.share_steps, use_ckpt=use_ckpt)
        ok = n = 0
        preds = []
        bins = torch.zeros(10, 3, dtype=torch.float64)
        with torch.inference_mode():
            for s in test_shard:
                logp = forward_logp(s.audio, s.question, s.choices, False)
                pred = int(logp.argmax())
                conf = float(logp.exp().max().item())
                correct = int(pred == gold_index(s))
                n += 1
                ok += correct
                preds.append({"id": s.id, "pred": pred, "gold": gold_index(s), "conf": conf})
                b = min(9, int(conf * 10))
                bins[b, 0] += conf
                bins[b, 1] += 1
                bins[b, 2] += correct

        if world_size > 1:
            box = torch.tensor([ok, n], dtype=torch.float64)
            dist.all_reduce(box)
            dist.all_reduce(bins)
            ok, n = int(box[0].item()), int(box[1].item())

        acc = ok / max(1, n)
        total = bins[:, 1].sum().item()
        mean_conf = bins[:, 0].sum().item() / max(1.0, total)
        ece = 0.0
        for b in range(10):
            nb = bins[b, 1].item()
            if nb > 0:
                ece += nb / total * abs(bins[b, 0].item() / nb - bins[b, 2].item() / nb)

        eval_out[r_eval] = {"acc": acc, "ece": ece, "conf": mean_conf, "n": n}
        if rank == 0:
            print(f"[test R={r_eval}] 准确率 {100*acc:.2f}%  平均置信 {100*mean_conf:.1f}%  "
                  f"ECE {100*ece:.2f}%  (n={n})", flush=True)
            tr.log({"test/acc_R%d" % r_eval: acc, "test/ece_R%d" % r_eval: ece}, step=step)
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            if r_eval == eval_rs[-1]:
                lora_sd = {k: v.detach().cpu() for k, v in llm.state_dict().items()
                           if ".A." in k or ".B." in k}
                torch.save({
                    "anchor_id": anchor_id, "anchor_vec": anchor_param.detach().cpu(),
                    "delta": delta.detach().cpu(), "label_ids": label_ids,
                    "lora_r": args.lora_r, "loop_k": args.loop_k, "loop_r": args.loop_r,
                    "share_steps": args.share_steps, "lora": lora_sd,
                    "eval": eval_out, "n_test": n,
                }, args.out)
                Path(str(args.out) + ".preds.json").write_text(
                    json.dumps(preds, ensure_ascii=False), encoding="utf-8")

    if rank == 0:
        tr.summary({f"test/acc_R{r}": v["acc"] for r, v in eval_out.items()})
        tr.file(args.out, name=f"{run_id}-loop", kind="model")
        tr.finish()
        print(f"[done] -> {args.out}", flush=True)

    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
