"""在 Qwen3-Omni-Thinking + MMAR 上复现 arXiv 2610.03935 §6 的
Reasoning-to-Readout Self-Distillation（Eq. 12）。

- 学生：不带 thinking 的首 token 读出（paper 格式：无 chat template、
  题面 + "The correct answer is ("），只在 A/B/C/D 标签 token 上归一化。
- 教师：2 条采样 thinking 链的链末读出分布平均 q̄（qwen3omni-chains-readout）。
- 目标：L = CE(q̄, p_θ) + κ · KL(p0 || p_θ)，κ=0.05，p0 为冻结的原始读出分布。
- 训练：LoRA（默认只挂 thinker 文本层 attention 投影），按 video_id 分组划分 train/test。

用法：
  python train/rrsd_qwen3omni.py --precompute-only   # 缓存 processor 输出
  CUDA_VISIBLE_DEVICES=1,2 python train/rrsd_qwen3omni.py --epochs 2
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))

from mmar_data import load_mmar  # noqa: E402
from gen_mmar_qwen3omni import load_wav_16k  # noqa: E402

DEFAULT_MODEL = "/ssd/common/LLMs/Qwen3-Omni-30B-A3B-Thinking"
DEFAULT_META = "/ssd/yanjc/Data/audio/mmar/meta/MMAR-meta.json"
DEFAULT_AUDIO_ROOT = "/ssd/yanjc/Data/audio/mmar/extract"
LETTERS = "ABCD"
LABEL_IDS = [32, 33, 34, 35]  # Qwen3 tokenizer: 'A'..'D'
AUDIO_PLACEHOLDER = "<|audio_start|><|audio_pad|><|audio_end|>"


class LoRALinear(torch.nn.Module):
    def __init__(self, base: torch.nn.Linear, r: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        self.base = base
        for p in base.parameters():
            p.requires_grad = False
        self.r = r
        self.scale = alpha / r
        dev, dtype = base.weight.device, base.weight.dtype
        self.lora_A = torch.nn.Parameter(torch.empty(r, base.in_features, device=dev, dtype=dtype))
        self.lora_B = torch.nn.Parameter(torch.zeros(base.out_features, r, device=dev, dtype=dtype))
        torch.nn.init.kaiming_uniform_(self.lora_A, a=5 ** 0.5)
        self.dropout = torch.nn.Dropout(dropout)

    def forward(self, x):
        out = self.base(x)
        h = self.dropout(x)
        h = torch.nn.functional.linear(h, self.lora_A)
        h = torch.nn.functional.linear(h, self.lora_B)
        return out + h * self.scale


def paper_text(s) -> str:
    opts = "\n".join(f"({LETTERS[i]}) {c}" for i, c in enumerate(s.choices))
    return AUDIO_PLACEHOLDER + f"{s.question}\n{opts}\nThe correct answer is ("


def video_id(sid: str) -> str:
    return sid.split("_", 1)[0]


def split_ids(samples, split_seed=0, test_frac=0.15, val_frac=0.15):
    groups = sorted({video_id(s.id) for s in samples})
    rng = random.Random(split_seed)
    rng.shuffle(groups)
    n_test = max(1, int(len(groups) * test_frac))
    n_val = max(1, int(len(groups) * val_frac))
    test_g = set(groups[:n_test])
    val_g = set(groups[n_test:n_test + n_val])
    train, val, test = [], [], []
    for s in samples:
        g = video_id(s.id)
        (test if g in test_g else val if g in val_g else train).append(s.id)
    return train, val, test


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", default=DEFAULT_MODEL)
    p.add_argument("--meta", default=DEFAULT_META)
    p.add_argument("--audio-root", default=DEFAULT_AUDIO_ROOT)
    p.add_argument("--cache", default="/home/yanjc/awlt_results/rrsd_cache.pt")
    p.add_argument("--teacher", default="/home/yanjc/awlt_results/qwen3omni-chains-readout/rows.json")
    p.add_argument("--p0", default="/home/yanjc/awlt_results/qwen3omni-readout-probe/direct_plain/rows.json")
    p.add_argument("--out", default="/home/yanjc/awlt_results/rrsd_qwen3omni.pt")
    p.add_argument("--precompute-only", action="store_true")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--kappa", type=float, default=0.05)
    p.add_argument("--split-seed", type=int, default=0)
    p.add_argument("--test-frac", type=float, default=0.15)
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--max-memory-gb", type=float, default=0.0,
                   help=">0 时给每张可见 GPU 设置上限（GiB）")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--grad-ckpt", action="store_true")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--dump-probs", default=None)
    p.add_argument("--load-lora", default=None)
    p.add_argument("--train-limit", type=int, default=None)
    p.add_argument("--eval-limit", type=int, default=None)
    return p.parse_args()


def build_cache(args, samples):
    from transformers import Qwen3OmniMoeProcessor
    proc = Qwen3OmniMoeProcessor.from_pretrained(args.model_path)
    cache = {}
    t0 = time.time()
    for i, s in enumerate(samples, 1):
        inp = proc(text=paper_text(s), audio=[load_wav_16k(s.audio)],
                   return_tensors="pt", padding=True)
        cache[s.id] = {
            "input_ids": inp["input_ids"].squeeze(0),
            "attention_mask": inp["attention_mask"].squeeze(0),
            "input_features": inp["input_features"].squeeze(0).to(torch.bfloat16),
            "feature_attention_mask": inp["feature_attention_mask"].squeeze(0),
        }
        if i % 100 == 0:
            print(f"[cache] {i}/{len(samples)} {time.time()-t0:.1f}s", flush=True)
    torch.save(cache, args.cache)
    print(f"[cache] saved {len(cache)} -> {args.cache}", flush=True)


def load_probs(rows_path, key):
    rows = json.loads(Path(rows_path).read_text(encoding="utf-8"))
    out = {}
    for r in rows:
        if key in r:
            p = r[key]
        else:
            p = r["probs"]
        arr = torch.tensor([p[L] for L in LETTERS], dtype=torch.float32)
        arr = arr / arr.sum().clamp_min(1e-8)
        out[r["id"]] = arr
    return out


def acc_and_metrics(preds, probs, gold_letters, choices, answer_texts):
    # gold_letters: 0..3 or None; use official string_match for consistency
    sys.path.insert(0, "/ssd/yanjc/Data/audio/mmar/meta")
    from evaluation import string_match
    n = len(preds)
    ok = 0
    confs, corrs = [], []
    for i in range(n):
        c = string_match(answer_texts[i], choices[i][preds[i]], choices[i])
        ok += int(c)
        confs.append(float(probs[i].max()))
        corrs.append(int(c))
    acc = ok / n
    conf = sum(confs) / n
    brier = sum((c - y) ** 2 for c, y in zip(confs, corrs)) / n
    eb = [0.0] * 10
    cnt = [0] * 10
    for c, y in zip(confs, corrs):
        b = min(int(c * 10), 9)
        eb[b] += y
        cnt[b] += 1
    ece = sum(abs(eb[b] / cnt[b] - (b + 0.5) / 10) * cnt[b] / n for b in range(10) if cnt[b])
    return {"acc": round(100 * acc, 2), "conf": round(conf, 4),
            "brier": round(brier, 4), "ece": round(ece, 4), "n": n}


def collate(cache, ids, device, dtype):
    B = len(ids)
    Lmax = max(cache[i]["input_ids"].shape[0] for i in ids)
    Tmax = max(cache[i]["input_features"].shape[-1] for i in ids)
    input_ids = torch.zeros((B, Lmax), dtype=torch.long)
    attention_mask = torch.zeros((B, Lmax), dtype=torch.long)
    input_features = torch.zeros((B, 128, Tmax), dtype=dtype)
    feature_mask = torch.zeros((B, Tmax), dtype=torch.int32)
    lens = []
    for b, sid in enumerate(ids):
        c = cache[sid]
        L = c["input_ids"].shape[0]
        T = c["input_features"].shape[-1]
        input_ids[b, :L] = c["input_ids"]
        attention_mask[b, :L] = c["attention_mask"]
        input_features[b, :, :T] = c["input_features"].to(dtype)
        feature_mask[b, :T] = c["feature_attention_mask"].to(torch.int32)
        lens.append(int(c["attention_mask"].sum()))
    return input_ids.to(device), attention_mask.to(device), input_features.to(device), feature_mask.to(device), lens


def get_logits_batch(model, cache, ids, device, dtype):
    input_ids, attention_mask, input_features, feature_mask, lens = collate(cache, ids, device, dtype)
    out = model(
        input_ids=input_ids, attention_mask=attention_mask,
        input_features=input_features, feature_attention_mask=feature_mask,
        use_cache=False,
    )
    logits = out.logits
    rows = []
    for b, l in enumerate(lens):
        rows.append(logits[b, l - 1, LABEL_IDS].float())
    return torch.log_softmax(torch.stack(rows), dim=-1)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    samples = load_mmar(args.meta, args.audio_root)
    samples = [s for s in samples if len(s.choices) == 4]
    ids = [s.id for s in samples]
    if not Path(args.cache).exists():
        build_cache(args, samples)
    if args.precompute_only:
        return
    cache = torch.load(args.cache, map_location="cpu")

    teacher = load_probs(args.teacher, "q_avg")
    p0 = load_probs(args.p0, "probs")
    keep = set(teacher) & set(p0) & set(cache)
    samples = [s for s in samples if s.id in keep]
    sid2s = {s.id: s for s in samples}
    train_ids, val_ids, test_ids = split_ids(samples, args.split_seed, args.test_frac, args.val_frac)
    if args.train_limit:
        train_ids = train_ids[:args.train_limit]
    if args.eval_limit:
        val_ids = val_ids[:args.eval_limit]; test_ids = test_ids[:args.eval_limit]
    print(f"[split] train {len(train_ids)} val {len(val_ids)} test {len(test_ids)}", flush=True)

    from transformers import Qwen3OmniMoeConfig, Qwen3OmniMoeThinkerForConditionalGeneration
    t0 = time.time()
    cfg = Qwen3OmniMoeConfig.from_pretrained(args.model_path).thinker_config
    load_kwargs = dict(config=cfg, dtype=torch.bfloat16, attn_implementation="sdpa")
    if args.max_memory_gb:
        n_gpu = torch.cuda.device_count()
        mm = {i: f"{args.max_memory_gb}GiB" for i in range(n_gpu)}
        mm["cpu"] = "64GiB"
        load_kwargs.update(device_map="auto", max_memory=mm)
    else:
        load_kwargs.update(device_map="auto")
    model = Qwen3OmniMoeThinkerForConditionalGeneration.from_pretrained(args.model_path, **load_kwargs)
    model.eval()
    print(f"[model] loaded in {time.time()-t0:.1f}s", flush=True)

    # 冻结全部参数 + 文本层 attention 的 LoRA（手写线性层包装，避免 MoE/PEFT 兼容问题）
    for p in model.parameters():
        p.requires_grad = False
    import re
    pat = re.compile(r"model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)$")
    modules = dict(model.named_modules())
    targets = [(n, m) for n, m in modules.items()
               if pat.search(n) and isinstance(m, torch.nn.Linear)]
    for name, mod in targets:
        parent_name, attr = name.rsplit(".", 1)
        setattr(modules[parent_name], attr, LoRALinear(mod, args.lora_r, args.lora_alpha, 0.0))
    if args.load_lora:
        ck = torch.load(args.load_lora, map_location="cpu")
        sd = ck.get("lora", ck)
        missing = model.load_state_dict(sd, strict=False)
        print(f"[load-lora] {args.load_lora}: missing={len(missing.missing_keys)} unexpected={len(missing.unexpected_keys)}", flush=True)
    if args.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    print(f"[lora] replaced {len(targets)} linears; trainable tensors {len(trainable)} "
          f"params {sum(model.get_parameter(n).numel() for n in trainable)}", flush=True)
    device = model.get_input_embeddings().weight.device
    dtype = torch.bfloat16

    def eval_ids(sel_ids, tag):
        model.eval()
        preds, probs, choices, ans = [], [], [], []
        with torch.no_grad():
            for b0 in range(0, len(sel_ids), max(1, args.batch_size)):
                chunk = sel_ids[b0:b0 + max(1, args.batch_size)]
                lps = get_logits_batch(model, cache, chunk, device, dtype)
                for sid, lp in zip(chunk, lps):
                    pr = lp.exp()
                    preds.append(int(pr.argmax()))
                    probs.append(pr.float().cpu())
                    s = sid2s[sid]
                    choices.append(s.choices)
                    ans.append(s.answer)
        m = acc_and_metrics(preds, probs, None, choices, ans)
        # 教师/原始读出的同集合参照
        tq = torch.stack([teacher[i] for i in sel_ids])
        p0q = torch.stack([p0[i] for i in sel_ids])
        mt = acc_and_metrics([int(x.argmax()) for x in tq], list(tq), None, choices, ans)
        m0 = acc_and_metrics([int(x.argmax()) for x in p0q], list(p0q), None, choices, ans)
        print(f"[{tag}] student {m} | teacher {mt['acc']}% conf {mt['conf']} ece {mt['ece']} | p0 {m0['acc']}%",
              flush=True)
        if args.dump_probs:
            rows_out = []
            for j, sid in enumerate(sel_ids):
                rows_out.append({
                    "id": sid, "pred": preds[j], "probs": probs[j].tolist(),
                    "answer": ans[j], "choices": choices[j],
                })
            Path(f"{args.dump_probs}.{tag}.json").write_text(
                json.dumps(rows_out, ensure_ascii=False), encoding="utf-8")
        model.train()
        return m, mt, m0

    if args.eval_only:
        eval_ids(val_ids, "val"); eval_ids(test_ids, "test")
        return

    eval_ids(val_ids, "val-before")
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    best_val = -1.0
    for ep in range(1, args.epochs + 1):
        random.Random(args.seed + ep).shuffle(train_ids)
        t1 = time.time()
        tot = 0.0
        bs = max(1, args.batch_size)
        n_steps = 0
        for b0 in range(0, len(train_ids), bs):
            chunk = train_ids[b0:b0 + bs]
            lp = get_logits_batch(model, cache, chunk, device, dtype)
            q = torch.stack([teacher[i] for i in chunk]).to(device)
            p_ref = torch.stack([p0[i] for i in chunk]).to(device)
            ce = -(q * lp).sum(dim=-1).mean()
            kl = (p_ref * (p_ref.clamp_min(1e-8).log() - lp)).sum(dim=-1).mean()
            loss = ce + args.kappa * kl
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            n_steps += 1
            tot += float(loss)
            k = b0 + len(chunk)
            if n_steps % 10 == 0 or k == len(train_ids):
                print(f"[train] ep {ep} {k}/{len(train_ids)} loss {tot/n_steps:.4f} "
                      f"({(time.time()-t1)/k:.2f}s/条)", flush=True)
        m_val, _, _ = eval_ids(val_ids, f"val-ep{ep}")
        m_test, _, _ = eval_ids(test_ids, f"test-ep{ep}")
        if m_val["acc"] >= best_val:
            best_val = m_val["acc"]
            ckpt = {"lora": {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad},
                    "args": vars(args), "val": m_val, "test": m_test}
            torch.save(ckpt, args.out)
            print(f"[save] -> {args.out} (val acc {best_val})", flush=True)
    print("[done]", flush=True)


if __name__ == "__main__":
    main()
