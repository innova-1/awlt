"""训练一个锚点 token：题面末尾接 <|answer|>，直接读出答案字母。

目标：位置边缘化（docs/sii-rrsd.md §2.7）把 MMAR 读出从 62.68% 提到 65.49%、
ECE 12.84 → 6.97，但代价是 k 次前向。这里训练一个锚点，让**一次前向**逼近它。

训练数据：MMAR 四选一题，按**视频 id** 切分（同一视频的不同片段会互相泄漏）。
切分用独立 RNG，与 rank 无关——若各 rank 切分不同，训练步数就会不同，
集合通信随之错位。

"不会做"的选项：题面多给一个 "(E) I'm not sure."，按比例注入**错配音频**，
目标就是 E。学到的是"音频对不上任何选项时弃答"，而不是"第五个选项"。

可训练参数只有两处：锚点 token 的输入嵌入行、标签 logits 上的增量。主干冻结，
反向靠梯度检查点控显存。

多卡：每 rank 一个进程（由 train/launch_dp.sh 启动），梯度用 **gloo** all_reduce。
本机卡间没有 P2P，NCCL 不可用；待同步的只有 4096+5 个数，gloo 足够。

用法：
  train/launch_dp.sh 29550 3,5,6,7 --epochs 12 --wandb-mode offline
"""

from __future__ import annotations

import argparse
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
ABSTAIN = "(E) I'm not sure."
N_LABELS = 5          # A..E，E 为弃答


class AnchorEmbedding(torch.nn.Module):
    """包住原嵌入表，只把锚点那一行换成可训练参数。

    不能用前向钩子里的原地赋值：`out[mask] = param` 写进不需要梯度的张量会断梯度链。
    这里用 torch.where 拼接，锚点参数作为叶子直接进计算图。
    """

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
    """金标与选项 strip 后精确匹配。MMAR 里极少数题的金标是改写过的表述，
    对不上选项，必须剔除——否则训练到一半才崩，多卡还会连带其它 rank。"""
    a = sample.answer.strip()
    for i, c in enumerate(sample.choices):
        if c.strip() == a:
            return i
    return None


def video_id(sid: str) -> str:
    """MMAR 的 id 形如 `<video>_00-11-10_00-11-30`，取视频段作为分组键。"""
    parts = sid.rsplit("_", 2)
    return parts[0] if len(parts) == 3 else sid


def render(question: str, choices: list[str]) -> str:
    opts = [f"({LETTERS[i]}) {c}" for i, c in enumerate(choices)]
    opts.append(ABSTAIN)
    return (f"{question}\n" + "\n".join(opts) +
            "\n\nAnswer with the option's letter and its full text.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default="/ssd/yanjc/models/SALMONN-2-8B")
    ap.add_argument("--out", default="/ssd/yanjc/results/anchor/anchor.pt")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--unknown-frac", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=3e-2)
    ap.add_argument("--cal-weight", type=float, default=0.0,
                    help="校准项权重 λ：loss = CE + λ·Brier。Brier 是 proper scoring rule，"
                         "同时惩罚错误与「把握与实际不符」；0 表示只看准确率")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-checkpoint", action="store_true")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--group", default="s1-anchor")
    ap.add_argument("--wandb-mode", default=None, choices=["online", "offline", "disabled"])
    ap.add_argument("--world-size", type=int, default=1)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--master-port", type=int, default=29517)
    args = ap.parse_args()
    run_worker(args.rank, args.world_size, args)


def run_worker(rank: int, world_size: int, args) -> None:
    random.seed(args.seed + rank)      # 只影响训练顺序，不影响切分
    torch.manual_seed(args.seed + rank)

    if world_size > 1:
        import torch.distributed as dist
        dist.init_process_group(backend="gloo",
                                init_method=f"tcp://127.0.0.1:{args.master_port}",
                                rank=rank, world_size=world_size)
        print(f"[dist] rank {rank} gloo 就绪", flush=True)

    raw = [s for s in load_mmar(META, AUDIO_ROOT, limit=args.limit) if len(s.choices) == 4]
    samples = [s for s in raw if gold_index(s) is not None]
    if rank == 0 and len(samples) != len(raw):
        print(f"[data] 剔除金标无法匹配的题 {len(raw) - len(samples)} 条")

    groups = sorted({video_id(s.id) for s in samples})
    split_rng = random.Random(args.seed)      # 独立 RNG：切分与 rank 无关
    split_rng.shuffle(groups)
    n_test = max(1, int(len(groups) * args.test_frac))
    test_groups = set(groups[:n_test])
    train = [s for s in samples if video_id(s.id) not in test_groups]
    test = [s for s in samples if video_id(s.id) in test_groups]

    train_shard = train[rank::world_size]
    test_shard = test[rank::world_size]
    steps_per_epoch = len(train) // world_size if world_size > 1 else len(train)
    if world_size > 1 and not train_shard:
        raise RuntimeError(f"rank {rank} 分不到训练数据（world_size={world_size} 太大）")
    if rank == 0:
        print(f"[data] 训练 {len(train)} / 测试 {len(test)}（{len(groups)} 组，留出 {n_test} 组）")
    print(f"[data] rank {rank}: 训练 {len(train_shard)} / 测试 {len(test_shard)}", flush=True)

    run_id = args.run_id or tracking.default_run_id()
    tr = tracking.init_tracker(
        run_id, args.group,
        vars(args) | {"n_train": len(train), "n_test": len(test),
                      "model": Path(args.model_path).name},
        tags=["anchor", "mmar"], job_type="train", mode=args.wandb_mode,
        enabled=(rank == 0))

    print(f"[load] rank {rank} 加载模型到 {args.device}", flush=True)
    adapter = Salmonn2Adapter(args.model_path, device=args.device, dtype="bfloat16")
    adapter.load()
    print(f"[load] rank {rank} 模型就绪", flush=True)

    tok = adapter.processor.tokenizer
    if ANCHOR not in tok.get_vocab():
        tok.add_special_tokens({"additional_special_tokens": [ANCHOR]})
        adapter.model.resize_token_embeddings(len(tok))
    anchor_id = tok.convert_tokens_to_ids(ANCHOR)
    label_ids = resolve_label_ids(tok, N_LABELS)

    for p in adapter.model.parameters():
        p.requires_grad_(False)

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
    opt = torch.optim.Adam([{"params": [anchor_param], "lr": args.lr},
                            {"params": [delta], "lr": args.lr}])

    def forward_logp(audio: str, question: str, choices: list[str], train_mode: bool):
        prompt = render(question, choices)
        inputs = adapter.build_inputs(audio, prompt)
        ids, attn = inputs["input_ids"], inputs["attention_mask"]
        anc = torch.tensor([[anchor_id]], dtype=ids.dtype, device=ids.device)
        ids = torch.cat([ids, anc], dim=1)
        attn = torch.cat([attn, torch.ones_like(anc)], dim=1)
        inputs = {k: v.to(args.device) for k, v in inputs.items() if hasattr(v, "to")}
        with (torch.enable_grad() if train_mode else torch.inference_mode()):
            out = adapter.model(
                input_ids=ids.to(args.device), attention_mask=attn.to(args.device),
                audio_features=inputs["audio_features"],
                audio_lengths=inputs["audio_lengths"],
                audio_counts=inputs["audio_counts"],
            )
            sub = out.logits[0, -1, :][label_ids].float() + delta
            return torch.log_softmax(sub, dim=-1)

    t0 = time.time()
    losses = []
    step = 0
    for epoch in range(args.epochs):
        random.shuffle(train_shard)
        for i in range(steps_per_epoch):
            s = train_shard[i % len(train_shard)]
            gold = gold_index(s)
            audio = s.audio
            used_unknown = 0
            if random.random() < args.unknown_frac:
                other = random.choice(train_shard)
                while other.id == s.id:
                    other = random.choice(train_shard)
                audio, gold, used_unknown = other.audio, N_LABELS - 1, 1

            logp = forward_logp(audio, s.question, s.choices, True)
            ce = -logp[gold]
            if args.cal_weight > 0:
                target = torch.zeros(N_LABELS, device=logp.device)
                target[gold] = 1.0
                brier = ((logp.exp() - target) ** 2).sum()
                loss = ce + args.cal_weight * brier
            else:
                brier = torch.zeros((), device=logp.device)
                loss = ce

            opt.zero_grad()
            loss.backward()
            if world_size > 1:
                import torch.distributed as dist
                for t in (anchor_param, delta):
                    if t.grad is not None:
                        g = t.grad.detach().cpu()
                        dist.all_reduce(g, op=dist.ReduceOp.SUM)
                        t.grad.copy_((g / world_size).to(t.grad.device))
            opt.step()

            losses.append(float(ce.item()))
            step += 1
            if step % 10 == 0 and rank == 0:
                tr.log({"train/ce": sum(losses[-10:]) / 10,
                        "train/brier": float(brier.item()),
                        "train/unknown": used_unknown,
                        "train/lr": opt.param_groups[0]["lr"]}, step=step)
            if (i + 1) % 50 == 0 and rank == 0:
                el = time.time() - t0
                print(f"[train] epoch {epoch+1} {i+1}/{steps_per_epoch}  "
                      f"ce={sum(losses[-50:])/50:.4f}  {el/step:.2f}s/条  "
                      f"显存 {torch.cuda.max_memory_allocated()/2**30:.1f} GiB", flush=True)

    ok = abstain = n = 0
    bins = torch.zeros(10, 3, dtype=torch.float64)   # 每箱：置信和 / 计数 / 正确数
    with torch.inference_mode():
        for s in test_shard:
            logp = forward_logp(s.audio, s.question, s.choices, False)
            pred = int(logp.argmax())
            conf = float(logp.exp().max().item())
            correct = int(pred == gold_index(s))
            n += 1
            abstain += pred == N_LABELS - 1
            ok += correct
            b = min(9, int(conf * 10))
            bins[b, 0] += conf
            bins[b, 1] += 1
            bins[b, 2] += correct

    if world_size > 1:
        import torch.distributed as dist
        box = torch.tensor([ok, abstain, n], dtype=torch.float64)
        dist.all_reduce(box)
        dist.all_reduce(bins)
        ok, abstain, n = int(box[0].item()), int(box[1].item()), int(box[2].item())

    acc = ok / max(1, n)
    ab = abstain / max(1, n)
    total = bins[:, 1].sum().item()
    mean_conf = bins[:, 0].sum().item() / max(1.0, total)
    ece = 0.0
    for b in range(10):
        nb = bins[b, 1].item()
        if nb > 0:
            ece += nb / total * abs(bins[b, 0].item() / nb - bins[b, 2].item() / nb)

    if rank == 0:
        print(f"[test] 准确率 {100*acc:.2f}%  弃答率 {100*ab:.1f}%  "
              f"平均置信 {100*mean_conf:.1f}%  ECE {100*ece:.2f}%  (n={n})", flush=True)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"anchor_id": anchor_id, "anchor_vec": anchor_param.detach().cpu(),
                    "delta": delta.detach().cpu(), "label_ids": label_ids,
                    "acc": acc, "abstain": ab, "ece": ece, "n_test": n}, args.out)
        tr.log({"test/acc": acc, "test/abstain": ab, "test/ece": ece,
                "test/conf": mean_conf}, step=step)
        tr.summary({"test/acc": acc, "test/abstain": ab, "test/ece": ece, "steps": step})
        tr.file(args.out, name=f"{run_id}-anchor", kind="model")
        tr.finish()
        print(f"[done] -> {args.out}", flush=True)

    if world_size > 1:
        import torch.distributed as dist
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
