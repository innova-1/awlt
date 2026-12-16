"""纯 LoRA 基线：不接特殊 token、不做蒸馏，在答案位置用 CE 训练。

用途：给"锚点 token 到底有没有用"提供对照。训练集、切分、评测集与蒸馏学生完全一致，
差别只有三处：
    · 不追加 `<|answer|>`
    · 没有标签增量 delta
    · 目标是金标 CE，而不是 teacher 分布

用法：
    # 训练 + 在 MMAR 留出集上评测
    python train/lora_baseline.py --mode train
    # 用训好的权重评测 MMSU
    python train/lora_baseline.py --mode eval --data mmsu \
        --ckpt /ssd/yanjc/results/anchor/lora_baseline.pt
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "train"))

from adapters import Salmonn2Adapter  # noqa: E402
from readout import LETTERS, resolve_label_ids  # noqa: E402

META = "/ssd/yanjc/Data/audio/mmar/meta/MMAR-meta.json"
AUDIO_ROOT = "/ssd/yanjc/Data/audio/mmar/extract"
MMSU_ROOT = "/ssd/yanjc/Data/audio/mmsu"


def gold_index(choices, answer) -> int | None:
    if answer is None or any(c is None for c in choices):
        return None
    a = answer.strip()
    for i, c in enumerate(choices):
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


def load_mmar_rows() -> list[dict]:
    sys.path.insert(0, str(ROOT / "eval"))
    from mmar_data import load_mmar

    rows = []
    for s in load_mmar(META, AUDIO_ROOT):
        if len(s.choices) != 4:
            continue
        g = gold_index(s.choices, s.answer)
        if g is None:
            continue
        rows.append({"id": s.id, "audio": s.audio, "question": s.question,
                     "choices": s.choices, "gold": g})
    return rows


def split_mmar(rows: list[dict], split_seed: int, test_frac: float):
    groups = sorted({video_id(r["id"]) for r in rows})
    rng = random.Random(split_seed)
    rng.shuffle(groups)
    n_test = max(1, int(len(groups) * test_frac))
    keep = set(groups[:n_test])
    return ([r for r in rows if video_id(r["id"]) not in keep],
            [r for r in rows if video_id(r["id"]) in keep])


def load_mmsu() -> list[dict]:
    rows = []
    for line in (Path(MMSU_ROOT) / "manifest.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        g = gold_index(r["choices"], r["answer"])
        if g is None or not Path(r["audio"]).exists():
            continue
        rows.append({"id": r["id"], "audio": r["audio"], "question": r["question"],
                     "choices": r["choices"], "gold": g})
    return rows


def build(args):
    adapter = Salmonn2Adapter(args.model_path, device=args.device, dtype="bfloat16")
    adapter.load()
    label_ids = resolve_label_ids(adapter.processor.tokenizer, 4)
    if args.lora_r > 0:
        from peft import LoraConfig, get_peft_model
        adapter.model.base_llm = get_peft_model(
            adapter.model.base_llm,
            LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r,
                       target_modules=["q_proj"], bias="none", task_type="CAUSAL_LM"))
        adapter.model.base_llm.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
    return adapter, label_ids


def forward_logp(adapter, label_ids, r, train_mode):
    inputs = adapter.build_inputs(r["audio"], render(r["question"], r["choices"]))
    inputs = {k: v.to(adapter.device) for k, v in inputs.items() if hasattr(v, "to")}
    with (torch.enable_grad() if train_mode else torch.inference_mode()):
        out = adapter.model(input_ids=inputs["input_ids"],
                            attention_mask=inputs["attention_mask"],
                            audio_features=inputs["audio_features"],
                            audio_lengths=inputs["audio_lengths"],
                            audio_counts=inputs["audio_counts"])
        return torch.log_softmax(out.logits[0, -1, :][label_ids].float(), dim=-1)


def evaluate(adapter, label_ids, rows) -> tuple[float, float, list[dict], list[float]]:
    ok = 0
    confs, secs, preds = [], [], []
    with torch.inference_mode():
        for i, r in enumerate(rows, 1):
            t0 = time.time()
            logp = forward_logp(adapter, label_ids, r, False)
            probs = logp.exp()
            pred = int(probs.argmax())
            secs.append(time.time() - t0)
            confs.append(float(probs.max()))
            ok += pred == r["gold"]
            preds.append({"id": r["id"], "pred": pred, "gold": r["gold"],
                          "conf": float(probs.max())})
            if i % 200 == 0:
                print(f"  {i}/{len(rows)} ...", flush=True)
    n = len(rows)
    return ok / n, statistics.fmean(confs), preds, secs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["train", "eval"], default="train")
    ap.add_argument("--data", choices=["mmar", "mmsu"], default="mmar")
    ap.add_argument("--model-path", default="/ssd/yanjc/models/SALMONN-2-8B")
    ap.add_argument("--ckpt", default="/ssd/yanjc/results/anchor/lora_baseline.pt")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lora-r", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    adapter, label_ids = build(args)

    if args.mode == "eval":
        rows = load_mmsu() if args.data == "mmsu" else load_mmar_rows()
        sd = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        _, unexpected = adapter.model.base_llm.load_state_dict(sd["lora"], strict=False)
        print(f"[lora] 载入 {len(sd['lora'])} 张量，多余 {len(unexpected)}", flush=True)
        acc, conf, preds, secs = evaluate(adapter, label_ids, rows)
        s = sorted(secs)
        print(f"\n=== {args.data} n={len(rows)}  准确率 {100*acc:.2f}%  平均置信 {100*conf:.1f}%")
        print(f"  中位 {1000*statistics.median(s):.0f} ms  P95 {1000*s[int(0.95*len(s))]:.0f} ms")
        Path(args.ckpt + f".{args.data}.preds.json").write_text(
            json.dumps(preds, ensure_ascii=False), encoding="utf-8")
        return

    rows = load_mmar_rows()
    train, test = split_mmar(rows, args.split_seed, args.test_frac)
    print(f"[data] 训练 {len(train)} / 测试 {len(test)}", flush=True)

    params = [p for n, p in adapter.model.base_llm.named_parameters()
              if p.requires_grad and "lora_" in n]
    opt = torch.optim.AdamW(params, lr=args.lr)
    random.seed(args.seed)
    t0 = time.time()
    step = 0
    for ep in range(args.epochs):
        random.shuffle(train)
        for i, r in enumerate(train, 1):
            logp = forward_logp(adapter, label_ids, r, True)
            loss = -logp[r["gold"]]
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
            if i % 100 == 0:
                print(f"[train] ep{ep+1} {i}/{len(train)}  ce={loss.item():.3f}  "
                      f"{(time.time()-t0)/step:.2f}s/条", flush=True)

    acc, conf, preds, secs = evaluate(adapter, label_ids, test)
    print(f"\n=== MMAR 留出 n={len(test)}  准确率 {100*acc:.2f}%  平均置信 {100*conf:.1f}%")
    Path(args.ckpt).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"lora": {k: v.detach().cpu() for k, v in
                         adapter.model.base_llm.state_dict().items() if "lora_" in k},
                "lora_r": args.lora_r, "acc": acc}, args.ckpt)
    Path(args.ckpt + ".mmar.preds.json").write_text(json.dumps(preds), encoding="utf-8")
    print(f"[done] -> {args.ckpt}")


if __name__ == "__main__":
    main()
