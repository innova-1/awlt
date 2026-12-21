"""按 arXiv 2610.03935 §6 / Appendix F 的设置，在 Qwen3-Omni-Thinking + MMAR 上做
Reasoning-to-Readout Self-Distillation（修正版）。

相对旧版 train/rrsd_qwen3omni.py 的修正：
  - prompt 严格用 F.1 模板（State/Question/Options），student 与 teacher 链生成共用同一 body；
  - student prompt = chat_prefix(body) + "The correct answer is ("（与 chain_end 的 chat 包装一致）；
  - 支持 2–6 选项（标签 A–F，单 token）；
  - p0 用同一个 HF 前向、同一 prompt 计算（不再用 vLLM p0）；
  - 按论文训练设置：LoRA r=64 α=128、lr 5e-5、AdamW + 3% warmup + cosine、1 epoch；
  - teacher 链截断/无效或两链 top 不一致的题从训练集剔除（F.4）。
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
sys.path.insert(0, str(ROOT / "eval" / "probes"))

from mmar_data import load_mmar  # noqa: E402
from gen_mmar_qwen3omni import load_wav_16k  # noqa: E402
from paper_template import ANSWER_PREFIX, LETTERS, chat_prefix, labels_for, paper_body  # noqa: E402

DEFAULT_MODEL = "/ssd/common/LLMs/Qwen3-Omni-30B-A3B-Thinking"
DEFAULT_META = "/ssd/yanjc/Data/audio/mmar/meta/MMAR-meta.json"
DEFAULT_AUDIO_ROOT = "/ssd/yanjc/Data/audio/mmar/extract"
LABEL_IDS = [32, 33, 34, 35, 36, 37]  # 'A'..'F'
N_LABELS_MAX = 6


def student_text(s) -> str:
    return chat_prefix(paper_body(s.question, s.choices)) + ANSWER_PREFIX


def video_id(sid: str) -> str:
    return sid.split("_", 1)[0]


def split_ids(samples, split_seed=0, test_frac=0.15, val_frac=0.15):
    groups = sorted({video_id(s.id) for s in samples})
    rng = random.Random(split_seed); rng.shuffle(groups)
    n_test = max(1, int(len(groups) * test_frac))
    n_val = max(1, int(len(groups) * val_frac))
    test_g = set(groups[:n_test]); val_g = set(groups[n_test:n_test + n_val])
    train, val, test = [], [], []
    for s in samples:
        g = video_id(s.id)
        (test if g in test_g else val if g in val_g else train).append(s.id)
    return train, val, test


class LoRALinear(torch.nn.Module):
    def __init__(self, base: torch.nn.Linear, r: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        self.base = base
        for p in base.parameters():
            p.requires_grad = False
        self.r = r; self.scale = alpha / r
        dev, dtype = base.weight.device, base.weight.dtype
        self.lora_A = torch.nn.Parameter(torch.empty(r, base.in_features, device=dev, dtype=dtype))
        self.lora_B = torch.nn.Parameter(torch.zeros(base.out_features, r, device=dev, dtype=dtype))
        torch.nn.init.kaiming_uniform_(self.lora_A, a=5 ** 0.5)
        self.dropout = torch.nn.Dropout(dropout)

    def forward(self, x):
        out = self.base(x)
        h = torch.nn.functional.linear(x, self.lora_A)
        h = torch.nn.functional.linear(h, self.lora_B)
        return out + h * self.scale


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", default=DEFAULT_MODEL)
    p.add_argument("--meta", default=DEFAULT_META)
    p.add_argument("--audio-root", default=DEFAULT_AUDIO_ROOT)
    p.add_argument("--cache", default="/home/yanjc/awlt_results/rrsd_paper_cache.pt")
    p.add_argument("--teacher", default="/home/yanjc/awlt_results/paper-chains-readout/rows.json")
    p.add_argument("--p0-file", default="/home/yanjc/awlt_results/paper_p0_hf.json")
    p.add_argument("--out", default="/home/yanjc/awlt_results/rrsd_paper_qwen3omni.pt")
    p.add_argument("--precompute-only", action="store_true")
    p.add_argument("--compute-p0", action="store_true")
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--load-lora", default=None)
    p.add_argument("--dump-probs", default=None)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--lora-r", type=int, default=64)
    p.add_argument("--lora-alpha", type=int, default=128)
    p.add_argument("--kappa", type=float, default=0.05)
    p.add_argument("--warmup-frac", type=float, default=0.03)
    p.add_argument("--split-seed", type=int, default=0)
    p.add_argument("--test-frac", type=float, default=0.15)
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--max-memory-gb", type=float, default=42.0)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-ckpt", action="store_true")
    p.add_argument("--train-limit", type=int, default=None)
    p.add_argument("--eval-limit", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-filter-teacher", action="store_true")
    return p.parse_args()


def build_cache(args, samples):
    from transformers import Qwen3OmniMoeProcessor
    proc = Qwen3OmniMoeProcessor.from_pretrained(args.model_path)
    cache = {}
    t0 = time.time()
    for i, s in enumerate(samples, 1):
        inp = proc(text=student_text(s), audio=[load_wav_16k(s.audio)],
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
        L = c["input_ids"].shape[0]; T = c["input_features"].shape[-1]
        input_ids[b, :L] = c["input_ids"]
        attention_mask[b, :L] = c["attention_mask"]
        input_features[b, :, :T] = c["input_features"].to(dtype)
        feature_mask[b, :T] = c["feature_attention_mask"].to(torch.int32)
        lens.append(int(c["attention_mask"].sum()))
    return (input_ids.to(device), attention_mask.to(device), input_features.to(device),
            feature_mask.to(device), lens)


def forward_label_logprobs(model, cache, ids, n_labels, device, dtype):
    input_ids, attention_mask, input_features, feature_mask, lens = collate(cache, ids, device, dtype)
    out = model(input_ids=input_ids, attention_mask=attention_mask,
                input_features=input_features, feature_attention_mask=feature_mask,
                use_cache=False)
    logits = out.logits
    rows = [logits[b, lens[b] - 1, LABEL_IDS].float() for b in range(len(ids))]
    z = torch.stack(rows)  # [B, 6]
    mask = torch.zeros_like(z, dtype=torch.bool)
    for b, n in enumerate(n_labels):
        mask[b, :n] = True
    z = z.masked_fill(~mask, -1e9)
    return torch.log_softmax(z, dim=-1), mask


def probs_dict_to_tensor(p):
    t = torch.zeros(N_LABELS_MAX, dtype=torch.float32)
    for i, L in enumerate(LETTERS[:N_LABELS_MAX]):
        t[i] = float(p.get(L, 0.0))
    return t


def load_probs_dict(path, key="probs"):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    out = {}
    if isinstance(raw, dict):
        for sid, p in raw.items():
            out[sid] = probs_dict_to_tensor(p)
        return out
    for r in raw:
        p = r[key] if key in r else r.get("q_avg", r.get("probs"))
        out[r["id"]] = probs_dict_to_tensor(p)
    return out


def metrics(preds, probs, choices, answers):
    sys.path.insert(0, "/ssd/yanjc/Data/audio/mmar/meta")
    from evaluation import string_match
    n = len(preds); ok = 0; confs = []; corrs = []
    for i in range(n):
        c = int(string_match(answers[i], choices[i][preds[i]], choices[i]))
        ok += c; confs.append(float(probs[i].max())); corrs.append(c)
    acc = ok / n; conf = sum(confs) / n
    brier = sum((c - y) ** 2 for c, y in zip(confs, corrs)) / n
    eb = [0.0] * 10; cnt = [0] * 10
    for c, y in zip(confs, corrs):
        b = min(int(c * 10), 9); eb[b] += y; cnt[b] += 1
    ece = sum(abs(eb[b] / cnt[b] - (b + 0.5) / 10) * cnt[b] / n for b in range(10) if cnt[b])
    return {"acc": round(100 * acc, 2), "conf": round(conf, 4),
            "brier": round(brier, 4), "ece": round(ece, 4), "n": n}


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    samples = load_mmar(args.meta, args.audio_root)
    samples = [s for s in samples if 2 <= len(s.choices) <= N_LABELS_MAX]
    if not Path(args.cache).exists():
        build_cache(args, samples)
    if args.precompute_only:
        return
    cache = torch.load(args.cache, map_location="cpu")
    sid2s = {s.id: s for s in samples}

    from transformers import Qwen3OmniMoeConfig, Qwen3OmniMoeThinkerForConditionalGeneration
    t0 = time.time()
    cfg = Qwen3OmniMoeConfig.from_pretrained(args.model_path).thinker_config
    load_kwargs = dict(config=cfg, dtype=torch.bfloat16, attn_implementation="sdpa",
                       device_map="auto")
    if args.max_memory_gb:
        n_gpu = torch.cuda.device_count()
        mm = {i: f"{args.max_memory_gb}GiB" for i in range(n_gpu)}; mm["cpu"] = "64GiB"
        load_kwargs["max_memory"] = mm
    model = Qwen3OmniMoeThinkerForConditionalGeneration.from_pretrained(args.model_path, **load_kwargs)
    model.eval()
    print(f"[model] loaded in {time.time()-t0:.1f}s", flush=True)
    device = model.get_input_embeddings().weight.device
    dtype = torch.bfloat16

    # ---- 计算 p0（HF 同 prompt 冻结读出） ----
    if args.compute_p0 or not Path(args.p0_file).exists():
        p0_out = {}
        ids_all = [s.id for s in samples]
        with torch.no_grad():
            for b0 in range(0, len(ids_all), args.batch_size):
                chunk = ids_all[b0:b0 + args.batch_size]
                n_lab = [len(sid2s[i].choices) for i in chunk]
                lp, _ = forward_label_logprobs(model, cache, chunk, n_lab, device, dtype)
                pr = lp.exp()
                for i, p in zip(chunk, pr):
                    p0_out[i] = {L: float(p[j]) for j, L in enumerate(LETTERS[:N_LABELS_MAX])}
                print(f"  [p0] {min(b0+args.batch_size, len(ids_all))}/{len(ids_all)}", flush=True)
        Path(args.p0_file).write_text(json.dumps(p0_out), encoding="utf-8")
        print(f"[p0] saved -> {args.p0_file}", flush=True)
    p0 = load_probs_dict(args.p0_file, "probs")
    if args.compute_p0 and not Path(args.teacher).exists():
        print("[p0] teacher file not ready; exit after p0", flush=True)
        return

    # ---- teacher q̄（vLLM 链末读出，按论文过滤） ----
    teacher_rows = {r["id"]: r for r in json.loads(Path(args.teacher).read_text(encoding="utf-8"))}
    teacher = {}; dropped = {}
    for sid, r in teacher_rows.items():
        trunc = any(r.get("trunc_per_chain", [False]))
        disagree = r["pred_per_chain"][0] != r["pred_per_chain"][1]
        if not args.no_filter_teacher and (trunc or disagree):
            dropped[sid] = "trunc" if trunc else "disagree"
            continue
        teacher[sid] = probs_dict_to_tensor(r["q_avg"])
    print(f"[teacher] kept {len(teacher)}, dropped {len(dropped)} "
          f"(trunc {sum(v=='trunc' for v in dropped.values())}, "
          f"disagree {sum(v=='disagree' for v in dropped.values())})", flush=True)

    keep = [s for s in samples if s.id in p0 and (s.id in teacher or s.id in dropped)]
    train_ids, val_ids, test_ids = split_ids(keep, args.split_seed, args.test_frac, args.val_frac)
    train_ids = [i for i in train_ids if i in teacher]
    if args.train_limit: train_ids = train_ids[:args.train_limit]
    if args.eval_limit: val_ids = val_ids[:args.eval_limit]; test_ids = test_ids[:args.eval_limit]
    print(f"[split] train {len(train_ids)} val {len(val_ids)} test {len(test_ids)}", flush=True)

    # ---- LoRA ----
    for p in model.parameters():
        p.requires_grad = False
    import re
    pat = re.compile(r"model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)$")
    modules = dict(model.named_modules())
    targets = [(n, m) for n, m in modules.items() if pat.search(n) and isinstance(m, torch.nn.Linear)]
    for name, mod in targets:
        parent_name, attr = name.rsplit(".", 1)
        setattr(modules[parent_name], attr, LoRALinear(mod, args.lora_r, args.lora_alpha, 0.0))
    if args.load_lora:
        ck = torch.load(args.load_lora, map_location="cpu"); sd = ck.get("lora", ck)
        miss = model.load_state_dict(sd, strict=False)
        print(f"[load-lora] missing={len(miss.missing_keys)} unexpected={len(miss.unexpected_keys)}", flush=True)
    if args.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    print(f"[lora] r={args.lora_r} alpha={args.lora_alpha} replaced {len(targets)} linears; "
          f"trainable {sum(p.numel() for p in model.parameters() if p.requires_grad)}", flush=True)

    def eval_ids(sel_ids, tag):
        model.eval()
        preds, probs, choices, ans = [], [], [], []
        with torch.no_grad():
            for b0 in range(0, len(sel_ids), args.batch_size):
                chunk = sel_ids[b0:b0 + args.batch_size]
                n_lab = [len(sid2s[i].choices) for i in chunk]
                lp, _ = forward_label_logprobs(model, cache, chunk, n_lab, device, dtype)
                pr = lp.exp()
                for sid, p in zip(chunk, pr):
                    p = p.float().cpu()
                    # 重新在有效标签上归一化
                    n = len(sid2s[sid].choices); q = torch.zeros_like(p); q[:n] = p[:n] / p[:n].sum()
                    preds.append(int(q.argmax())); probs.append(q)
                    s = sid2s[sid]; choices.append(s.choices); ans.append(s.answer)
        m = metrics(preds, probs, choices, ans)
        # 同集合的 p0 与 teacher 参照（teacher 缺失的题跳过）
        p0p = [p0[i] for i in sel_ids]
        m0 = metrics([int(p.argmax()) for p in p0p], p0p, choices, ans)
        tids = [j for j, i in enumerate(sel_ids) if i in teacher]
        mt = None
        if tids:
            tq = [teacher[sel_ids[j]] for j in tids]
            mt = metrics([int(p.argmax()) for p in tq], tq,
                         [choices[j] for j in tids], [ans[j] for j in tids])
        print(f"[{tag}] student {m} | p0 {m0['acc']}% conf {m0['conf']} ece {m0['ece']} | "
              f"teacher {mt['acc'] if mt else None}%", flush=True)
        if args.dump_probs:
            rows_out = [{"id": sel_ids[j], "pred": preds[j], "probs": probs[j].tolist(),
                         "answer": ans[j], "choices": choices[j]} for j in range(len(sel_ids))]
            Path(f"{args.dump_probs}.{tag}.json").write_text(json.dumps(rows_out), encoding="utf-8")
        model.train()
        return m, m0, mt

    if args.eval_only:
        eval_ids(val_ids, "val"); eval_ids(test_ids, "test"); return

    eval_ids(val_ids, "val-before"); eval_ids(test_ids, "test-before")
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    bs = max(1, args.batch_size)
    total_steps = args.epochs * math.ceil(len(train_ids) / bs)
    warmup = max(1, int(args.warmup_frac * total_steps))

    def lr_lambda(step):
        if step < warmup:
            return step / warmup
        p = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1 + math.cos(math.pi * p))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    best_val = -1.0
    for ep in range(1, args.epochs + 1):
        random.Random(args.seed + ep).shuffle(train_ids)
        t1 = time.time(); tot = 0.0; n_steps = 0
        for b0 in range(0, len(train_ids), bs):
            chunk = train_ids[b0:b0 + bs]
            n_lab = [len(sid2s[i].choices) for i in chunk]
            lp, mask = forward_label_logprobs(model, cache, chunk, n_lab, device, dtype)
            q = torch.stack([teacher[i] for i in chunk]).to(device).float()
            q = q * mask.float(); q = q / q.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            pref = torch.stack([p0[i] for i in chunk]).to(device).float()
            pref = pref * mask.float(); pref = pref / pref.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            ce = -(q * lp).sum(dim=-1).mean()
            kl = (pref * (pref.clamp_min(1e-8).log() - lp)).sum(dim=-1).mean()
            loss = ce + args.kappa * kl
            loss.backward(); opt.step(); opt.zero_grad(set_to_none=True); sched.step()
            n_steps += 1; tot += float(loss)
            k = b0 + len(chunk)
            if n_steps % 10 == 0 or k == len(train_ids):
                print(f"[train] ep {ep} {k}/{len(train_ids)} loss {tot/n_steps:.4f} "
                      f"lr {opt.param_groups[0]['lr']:.2e} ({(time.time()-t1)/k:.2f}s/条)", flush=True)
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
