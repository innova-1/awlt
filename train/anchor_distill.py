"""蒸馏：让"一次前向 + 锚点 token"逼近"4.3 次前向的位置边缘化"。

teacher 是位置边缘化分布 p_T（`train/build_teacher.py` 生成），先按温度 τ 标定，
避免学生继承 teacher 的过度自信。学生是题面末尾接 `<|answer|>` 的一次前向。

损失：
    KL( softmax(log p_T / τ) ‖ p_S )  +  λ·Brier(gold)

温度 τ 在训练集上拟合（最小化对金标的 NLL），只影响置信度，不改变 teacher 的 argmax。

与 train/anchor_train.py 的差别：
  · 四分类（去掉 "I'm not sure" 弃答项——teacher 没有定义它，上一轮它只带来干扰）
  · 目标不是金标 CE，而是 teacher 分布
  · 可选 LoRA（默认 q_proj，r=4）：主干不再完全冻结，这是容量瓶颈的另一个解法

多卡：与 anchor_train.py 相同，gloo all_reduce 全部可训练参数的梯度。

用法：
  train/launch_dp.sh 29560 3,4,5,6 --epochs 6 --teacher /ssd/yanjc/results/anchor/teacher.json \
      --lora-r 4 --wandb-mode offline
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "train"))

from adapters import Salmonn2Adapter  # noqa: E402
from mmar_data import load_mmar  # noqa: E402
import tracking  # noqa: E402
from readout import LETTERS, resolve_label_ids  # noqa: E402

META = "/ssd/yanjc/Data/audio/mmar/meta/MMAR-meta.json"
AUDIO_ROOT = "/ssd/yanjc/Data/audio/mmar/extract"
ANCHOR = "<|answer|>"
N_LABELS = 4


class AnchorEmbedding(torch.nn.Module):
    """包住原嵌入表，只把锚点那一行换成可训练参数（torch.where 保梯度）。"""

    def __init__(self, weight: torch.Tensor, anchor_id: int, anchor_param: torch.nn.Parameter):
        super().__init__()
        self.weight = weight
        self.anchor_id = anchor_id
        self.anchor_param = anchor_param

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        out = F.embedding(ids, self.weight)
        mask = (ids == self.anchor_id)
        if mask.any():
            v = self.anchor_param.to(out.dtype).view(1, 1, -1)
            out = torch.where(mask.unsqueeze(-1), v, out)
        return out


def gold_index(sample) -> int | None:
    a = sample.answer.strip()
    for i, c in enumerate(sample.choices):
        if c.strip() == a:
            return i
    return None


def video_id(sid: str) -> str:
    parts = sid.rsplit("_", 2)
    return parts[0] if len(parts) == 3 else sid


def render(question: str, choices: list[str]) -> str:
    opts = [f"({LETTERS[i]}) {c}" for i, c in enumerate(choices)]
    return (f"{question}\n" + "\n".join(opts) +
            "\n\nAnswer with the option's letter and its full text.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default="/ssd/yanjc/models/SALMONN-2-8B")
    ap.add_argument("--teacher", default="/ssd/yanjc/results/anchor/teacher.json")
    ap.add_argument("--out", default="/ssd/yanjc/results/anchor/anchor_distill.pt")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--lora-lr", type=float, default=1e-4)
    ap.add_argument("--lora-r", type=int, default=4, help="0 表示不开 LoRA")
    ap.add_argument("--cal-weight", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0, help="训练随机性（数据顺序、LoRA 初始化）")
    ap.add_argument("--no-anchor", action="store_true",
                    help="消融：不接 <|answer|>，直接在 assistant 轮末尾读 A–D。"
                         "与蒸馏学生只差 token 这一项")
    ap.add_argument("--split-seed", type=int, default=0,
                    help="切分随机性。与 --seed 分开，才能在**同一批留出题**上比较不同训练种子")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-checkpoint", action="store_true")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--group", default="s1-distill")
    ap.add_argument("--wandb-mode", default=None, choices=["online", "offline", "disabled"])
    ap.add_argument("--world-size", type=int, default=1)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--master-port", type=int, default=29517)
    args = ap.parse_args()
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
    groups = sorted({video_id(s.id) for s in samples})
    split_rng = random.Random(args.split_seed)
    split_rng.shuffle(groups)
    n_test = max(1, int(len(groups) * args.test_frac))
    test_groups = set(groups[:n_test])
    train = [s for s in samples if video_id(s.id) not in test_groups]
    test = [s for s in samples if video_id(s.id) in test_groups]
    train = [s for s in train if s.id in teacher]

    train_shard = train[rank::world_size]
    test_shard = test[rank::world_size]
    steps_per_epoch = len(train) // world_size if world_size > 1 else len(train)
    if rank == 0:
        print(f"[data] 训练 {len(train)} / 测试 {len(test)}  τ={tau:.2f}")
    print(f"[data] rank {rank}: 训练 {len(train_shard)} / 测试 {len(test_shard)}", flush=True)

    run_id = args.run_id or tracking.default_run_id("distill")
    tr = tracking.init_tracker(run_id, args.group,
                               vars(args) | {"n_train": len(train), "tau": tau},
                               tags=["distill", "mmar"], job_type="train",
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

    if args.lora_r > 0:
        from peft import LoraConfig, get_peft_model
        cfg = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r,
                         target_modules=["q_proj"], bias="none",
                         task_type="CAUSAL_LM")
        adapter.model.base_llm = get_peft_model(adapter.model.base_llm, cfg)
        n_lora = sum(p.numel() for p in adapter.model.base_llm.parameters() if p.requires_grad)
        print(f"[lora] r={args.lora_r} q_proj，可训练 {n_lora/1e6:.2f}M", flush=True)

    emb = adapter.model.get_input_embeddings()
    with torch.no_grad():
        anchor_vec = emb.weight[anchor_id].detach().float().clone()
    anchor_param = torch.nn.Parameter(anchor_vec)
    adapter.model.set_input_embeddings(
        AnchorEmbedding(emb.weight.detach(), anchor_id, anchor_param))

    if not args.no_checkpoint:
        adapter.model.base_llm.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
        print("[mem] 梯度检查点已开启", flush=True)

    delta = torch.zeros(N_LABELS, device=args.device, dtype=torch.float32, requires_grad=True)
    groups_params = [{"params": [anchor_param, delta], "lr": args.lr}]
    # 注意：anchor_param 通过 AnchorEmbedding 挂进了 base_llm，会出现在 base_llm.parameters() 里。
    # 若直接收集所有 requires_grad 的参数，它会同时进两个 param group，PyTorch 直接报错。
    lora_params = [p for n, p in adapter.model.base_llm.named_parameters()
                   if p.requires_grad and "lora_" in n]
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
            out = adapter.model(input_ids=ids.to(args.device), attention_mask=attn.to(args.device),
                                audio_features=inputs["audio_features"],
                                audio_lengths=inputs["audio_lengths"],
                                audio_counts=inputs["audio_counts"],
                                # 只要最后一位的 logits：整条序列的 lm_head 输出是显存大头之一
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
            kl = (q * (torch.log(q.clamp_min(1e-12)) - logp)).sum()
            if args.cal_weight > 0:
                gold = gold_index(s)
                target = torch.zeros(N_LABELS, device=logp.device)
                target[gold] = 1.0
                brier = ((logp.exp() - target) ** 2).sum()
                loss = kl + args.cal_weight * brier
            else:
                brier = torch.zeros((), device=logp.device)
                loss = kl

            opt.zero_grad()
            loss.backward()
            if world_size > 1:
                import torch.distributed as dist
                for p in adapter.model.parameters():
                    if p.requires_grad and p.grad is not None:
                        g = p.grad.detach().cpu()
                        dist.all_reduce(g, op=dist.ReduceOp.SUM)
                        p.grad.copy_((g / world_size).to(p.grad.device))
                # delta 不属于模型参数（是外挂的标签增量），单独同步
                if delta.grad is not None:
                    g = delta.grad.detach().cpu()
                    dist.all_reduce(g, op=dist.ReduceOp.SUM)
                    delta.grad.copy_((g / world_size).to(delta.grad.device))
            opt.step()

            losses.append(float(kl.item()))
            step += 1
            if step % 10 == 0 and rank == 0:
                tr.log({"train/kl": sum(losses[-10:]) / 10,
                        "train/brier": float(brier.item())}, step=step)
            if (i + 1) % 50 == 0 and rank == 0:
                el = time.time() - t0
                print(f"[train] epoch {epoch+1} {i+1}/{steps_per_epoch}  "
                      f"kl={sum(losses[-50:])/50:.4f}  {el/step:.2f}s/条  "
                      f"显存 {torch.cuda.max_memory_allocated()/2**30:.1f} GiB", flush=True)

    ok = n = 0
    preds = []                     # 逐题预测，用于配对检验
    bins = torch.zeros(10, 3, dtype=torch.float64)
    with torch.inference_mode():
        for s in test_shard:
            logp = forward_logp(s.audio, s.question, s.choices, False)
            pred = int(logp.argmax())
            conf = float(logp.exp().max().item())
            correct = int(pred == gold_index(s))
            n += 1
            ok += correct
            preds.append({"id": s.id, "pred": pred, "gold": gold_index(s),
                          "conf": conf})
            b = min(9, int(conf * 10))
            bins[b, 0] += conf
            bins[b, 1] += 1
            bins[b, 2] += correct

    if world_size > 1:
        import torch.distributed as dist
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

    if rank == 0:
        print(f"[test] 准确率 {100*acc:.2f}%  平均置信 {100*mean_conf:.1f}%  "
              f"ECE {100*ece:.2f}%  (n={n})", flush=True)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        lora_sd = {k: v.detach().cpu() for k, v in
                   adapter.model.base_llm.state_dict().items() if "lora_" in k}
        torch.save({"anchor_id": anchor_id, "anchor_vec": anchor_param.detach().cpu(),
                    "delta": delta.detach().cpu(), "label_ids": label_ids,
                    "lora_r": args.lora_r, "lora": lora_sd,
                    "acc": acc, "ece": ece, "n_test": n}, args.out)
        Path(str(args.out) + ".preds.json").write_text(
            json.dumps(preds, ensure_ascii=False), encoding="utf-8")
        tr.log({"test/acc": acc, "test/ece": ece, "test/conf": mean_conf}, step=step)
        tr.summary({"test/acc": acc, "test/ece": ece})
        tr.file(args.out, name=f"{run_id}-distill", kind="model")
        tr.finish()
        print(f"[done] -> {args.out}", flush=True)

    if world_size > 1:
        import torch.distributed as dist
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
