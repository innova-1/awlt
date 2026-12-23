"""MMAU-Pro 上的 C2C 训练（使用官方 C2C 仓库的 C2CProjector 与训练配方）。

Receiver : SII-Decision-4B（Qwen3.5-4B 混合架构，8 个 full_attention 层）。
Sharer   : SALMONN-2-8B（音频 KV，最后 8 层，terminal alignment）。
数据     : MMAU-Pro 有效多选题（音频 <= max-dur，manifest 里）；response 为
           "{label}) {choice_text}<|im_end|>"，按 C2C 的 SFT 方式对 response
           token 做 next-token CE（题目 token 的 label=-100）。
训练配方 : 官方 recipe——lr 1e-4、linear 调度、warmup 10%、wd 0.01、clip 1.0、
           gate Gumbel-sigmoid 温度 1.0 → 0.001、anneal_steps=总步数。

用法（qwen35 环境）：
  CUDA_VISIBLE_DEVICES=4 /ssd/yanjc/envs/qwen35/bin/python train/c2c_mmaup_sii4b.py --smoke
  CUDA_VISIBLE_DEVICES=4 /ssd/yanjc/envs/qwen35/bin/python train/c2c_mmaup_sii4b.py \
      --epochs 3 --accum 8 --save /home/yanjc/awlt_results/c2c_mmaup_fuser.pt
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
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, "/home/yanjc/C2C")

from mmaup_data import load_mmaup  # noqa: E402

SII_MODEL = "/ssd/yanjc/models/SII-Decision-4B-LoRA"
SALMONN_TOK = "/ssd/yanjc/models/SALMONN-2-8B"
KV_DIR = Path("/ssd/yanjc/awlt_results/mmaup_kv")
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
CUE = "The correct answer is ("
IM_END = "<|im_end|>"


def option_labels(tok):
    import string
    cands = list(string.ascii_uppercase) + [a + b for a in string.ascii_uppercase
                                            for b in string.ascii_uppercase]
    labels = [l for l in cands if len(tok.encode(l, add_special_tokens=False)) == 1][:255]
    assert len(labels) == 255
    return labels


def sii_body_spans(s, labels):
    head = f"State:\n\nQuestion: {s['question']}\nOptions:\n"
    pieces = [(len("State:\n\nQuestion: "), len("State:\n\nQuestion: ") + len(s["question"]))]
    body = head
    for i, c in enumerate(s["choices"]):
        L = labels[i]
        prefix = f"({L}) {L}: "
        start = len(body) + len(prefix)
        pieces.append((start, start + len(c)))
        body += prefix + c + ("\n" if i < len(s["choices"]) - 1 else "")
    return body, pieces


def sal_instr_spans(s):
    instr = f"Question: {s['question']}\nOptions:\n"
    pieces = [(len("Question: "), len("Question: ") + len(s["question"]))]
    for i, c in enumerate(s["choices"]):
        L = LETTERS[i]
        prefix = f"({L}) "
        start = len(instr) + len(prefix)
        pieces.append((start, start + len(c)))
        instr += prefix + c + ("\n" if i < len(s["choices"]) - 1 else "")
    instr += "\n" + CUE
    cs = instr.rfind(CUE)
    pieces.append((cs, cs + len(CUE)))
    return instr, pieces


def build_alignment(sii_tok, sal_tok, s, meta, labels, K=4):
    body, sii_pieces = sii_body_spans(s, labels)
    sii_prompt = sii_tok.apply_chat_template(
        [{"role": "user", "content": body}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False) + CUE
    enc = sii_tok(sii_prompt, add_special_tokens=False, return_offsets_mapping=True)
    r_ids = enc["input_ids"]; r_off = enc["offset_mapping"]
    if max(a for a, _ in r_off) <= len(sii_prompt) and any(b > len(sii_prompt) for _, b in r_off[:1]):
        raise RuntimeError("bad offsets")
    body_start = sii_prompt.find(body)
    assert body_start >= 0

    instr, sal_pieces = sal_instr_spans(s)
    n_audio = len(s["audio"])
    raw_prompt = "<audio>" * n_audio + instr.strip()
    sal_rendered = sal_tok.apply_chat_template(
        [{"role": "user", "content": raw_prompt}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False)
    sal_rendered = sal_rendered.replace("<audio>", "<|vision_start|><|vision_end|>")
    e2 = sal_tok(sal_rendered, add_special_tokens=False, return_offsets_mapping=True)
    s_ids = e2["input_ids"]; s_off = e2["offset_mapping"]
    assert s_ids == meta["input_ids"], "SALMONN tokenization mismatch with saved KV"
    instr_start = sal_rendered.find(instr)
    assert instr_start >= 0

    starts = meta["vision_starts"]; ael = meta["audio_embed_lengths"]
    T_s = meta["T_s"]
    assert len(s_ids) + sum(ael) == T_s, (len(s_ids), sum(ael), T_s)

    def expand(j):
        return j + sum(L for st, L in zip(starts, ael) if st < j)

    T_r = len(r_ids)
    contrib = [[] for _ in range(T_r)]
    for (rs, re), (ss, se) in zip(sii_pieces, sal_pieces):
        assert re - rs == se - ss
        rs_g = body_start + rs; re_g = body_start + re
        ss_g = instr_start + ss; se_g = instr_start + se
        for i, (a, b) in enumerate(r_off):
            lo = max(a, rs_g); hi = min(b, re_g)
            if hi <= lo:
                continue
            sal_lo = ss_g + (lo - rs_g); sal_hi = ss_g + (hi - rs_g)
            for j, (sa, sb) in enumerate(s_off):
                ov = min(sb, sal_hi) - max(sa, sal_lo)
                if ov > 0:
                    contrib[i].append((expand(j), ov))
    idx = torch.full((T_r, K), -1, dtype=torch.long)
    w = torch.zeros((T_r, K), dtype=torch.float32)
    for i, cs in enumerate(contrib):
        if not cs:
            continue
        agg = {}
        for pos, wt in cs:
            agg[pos] = agg.get(pos, 0) + wt
        top = sorted(agg.items(), key=lambda x: -x[1])[:K]
        tot = sum(v for _, v in top)
        for k, (pos, wt) in enumerate(top):
            idx[i, k] = pos; w[i, k] = wt / tot
    aligned = int((idx[:, 0] >= 0).sum())
    return r_ids, idx, w, aligned, sii_prompt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--accum", type=int, default=8, help="gradient_accumulation_steps")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-ratio", type=float, default=0.1)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--hidden-dim", type=int, default=1024)
    ap.add_argument("--intermediate-dim", type=int, default=1024)
    ap.add_argument("--num-layers", type=int, default=3)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--test-frac", type=float, default=0.1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--save", default="/home/yanjc/awlt_results/c2c_mmaup_fuser.pt")
    ap.add_argument("--out", default="/home/yanjc/awlt_results/c2c_mmaup_results.json")
    ap.add_argument("--load", default=None)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--skip-missing-kv", action="store_true", default=True)
    ap.add_argument("--world-size", type=int, default=1)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--master-port", type=int, default=29631)
    ap.add_argument("--no-reuse-prep", action="store_true",
                    help="不使用/不保存预处理缓存")
    ap.add_argument("--grad-ckpt", action="store_true",
                    help="projector 前向用非重入 checkpoint 压峰值显存")
    args = ap.parse_args()

    dist = None
    if args.world_size > 1:
        import datetime
        import torch.distributed as distmod
        dist = distmod
        dist.init_process_group(backend="gloo",
                                init_method=f"tcp://127.0.0.1:{args.master_port}",
                                rank=args.rank, world_size=args.world_size,
                                timeout=datetime.timedelta(hours=6))
        print(f"[dist] rank {args.rank}/{args.world_size} gloo ready", flush=True)
    rank = args.rank; ws = args.world_size

    torch.manual_seed(args.seed); random.seed(args.seed)
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
    from transformers.cache_utils import DynamicCache
    from transformers.optimization import get_scheduler
    from rosetta.model.projector import create_projector

    manifest = [json.loads(l) for l in open("/ssd/yanjc/Data/audio/mmaup/manifest.jsonl")]
    meta = json.loads((KV_DIR / "rows.json").read_text()) if (KV_DIR / "rows.json").exists() else {}
    keep = []
    for s in manifest:
        fp = KV_DIR / f"{s['id']}.pt"
        if s["id"] in meta and "skipped" not in meta[s["id"]] and fp.exists():
            keep.append(s)
    if args.limit:
        keep = keep[:args.limit]
    print(f"[data] manifest {len(manifest)} -> KV-ready {len(keep)}", flush=True)

    sii_tok = AutoTokenizer.from_pretrained(SII_MODEL)
    sal_tok = AutoTokenizer.from_pretrained(SALMONN_TOK, trust_remote_code=True)
    labels = option_labels(sii_tok)
    label_ids = torch.tensor([sii_tok.encode(l, add_special_tokens=False)[0] for l in labels])

    # 预处理：prompt + response + 对齐（先 prep，再按 examples.keys() 切分，避免跳过条目引发 KeyError）
    PREP_CACHE = Path(f"/home/yanjc/awlt_results/c2c_mmaup_examples_v1_{args.limit or 'all'}.pt")
    use_cache = (not args.smoke) and (not args.no_reuse_prep)
    t0 = time.time()
    if use_cache and PREP_CACHE.exists():
        examples = torch.load(PREP_CACHE, map_location="cpu", weights_only=False)
        print(f"[prep] cache hit {PREP_CACHE}: {len(examples)} 条", flush=True)
    elif (not args.smoke) and ws > 1 and rank != 0:
        # 轮询等 rank0 建完缓存（不用 gloo barrier，避免默认 30min 超时）
        print(f"[prep] rank {rank} waiting for cache {PREP_CACHE} ...", flush=True)
        while not PREP_CACHE.exists():
            time.sleep(10)
        examples = torch.load(PREP_CACHE, map_location="cpu", weights_only=False)
        print(f"[prep] rank {rank} loaded cache: {len(examples)} 条", flush=True)
    else:
        examples = {}
        for j, s in enumerate(keep):
            try:
                info = torch.load(KV_DIR / f"{s['id']}.pt", map_location="cpu")
                meta_s = {k: info[k] for k in ("input_ids", "vision_starts", "audio_embed_lengths", "T_s")}
                r_ids, idx, w, aligned, prompt = build_alignment(sii_tok, sal_tok, s, meta_s, labels)
            except Exception as e:
                print(f"[skip] {s['id']}: {type(e).__name__} {e}", flush=True)
                continue
            gold = s["gold"]
            lab = labels[gold]
            resp_text = f"{lab}) {s['choices'][gold]}" + IM_END
            resp_ids = sii_tok.encode(resp_text, add_special_tokens=False)
            T_r = len(r_ids); T_full = T_r + len(resp_ids)
            idx_f = torch.full((T_full, idx.shape[1]), -1, dtype=torch.long)
            w_f = torch.zeros((T_full, idx.shape[1]), dtype=torch.float32)
            idx_f[:T_r] = idx; w_f[:T_r] = w
            mask = torch.zeros(T_full, dtype=torch.float32); mask[:T_r] = (idx[:, 0] >= 0).float()
            full_ids = torch.tensor(r_ids + resp_ids, dtype=torch.long)
            labels_arr = torch.full((T_full,), -100, dtype=torch.long)
            labels_arr[T_r:] = torch.tensor(resp_ids, dtype=torch.long)
            examples[s["id"]] = {"id": s["id"], "full_ids": full_ids, "labels": labels_arr, "prompt_len": T_r,
                                 "n_choices": len(s["choices"]), "gold": gold,
                                 "idx": idx_f, "w": w_f, "mask": mask, "aligned": aligned,
                                 "resp_ids": resp_ids}
            if (j + 1) % 200 == 0:
                print(f"[prep] {j+1}/{len(keep)} {time.time()-t0:.0f}s", flush=True)
            if args.smoke and j >= 7:
                break
        print(f"[prep] done {len(examples)} in {time.time()-t0:.0f}s; avg aligned "
              f"{sum(e['aligned'] for e in examples.values())/len(examples):.1f}", flush=True)
        if use_cache:
            tmp = Path(str(PREP_CACHE) + ".tmp")
            torch.save(examples, tmp); tmp.replace(PREP_CACHE)
            print(f"[prep] saved cache -> {PREP_CACHE}", flush=True)

    # prep 完成后再切分，完全基于 examples.keys()
    ids = list(examples.keys())
    rng = random.Random(args.seed); rng.shuffle(ids)
    n_test = int(len(ids) * args.test_frac); n_val = int(len(ids) * args.val_frac)
    test_ids = set(ids[:n_test]); val_ids = set(ids[n_test:n_test + n_val])
    print(f"[split] train {len(ids)-n_test-n_val} val {n_val} test {n_test}", flush=True)

    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        SII_MODEL, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    backbone = model.model.language_model
    head = model.get_output_embeddings()
    text_cfg = model.config.text_config
    full_layers = [i for i, t in enumerate(text_cfg.layer_types) if t == "full_attention"]
    pairs = {rl: sl for rl, sl in zip(full_layers, range(36 - len(full_layers), 36))}
    print(f"[model] full_attention {full_layers} -> sharer {list(pairs.values())}", flush=True)

    train_ids = [i for i in ids if i not in val_ids and i not in test_ids]
    if args.smoke:
        train_ids = train_ids[:6]; val_ids = set(val_ids) if val_ids else set()
        smoke_ids = list(examples.keys())
        train_ids = smoke_ids[:6]; val_ids = set(smoke_ids[6:]); test_ids = set()
    # 多卡时每个 rank 只处理 1/ws 数据：总步数必须按 per-rank shard 算，
    # 否则 scheduler 只衰减一半、gate 温度 anneal 也慢一倍
    steps_per_epoch = max(1, math.ceil(math.ceil(len(train_ids) / max(1, ws)) / args.accum))
    total_steps = steps_per_epoch * args.epochs
    print(f"[sched] steps_per_epoch={steps_per_epoch} total_steps={total_steps}", flush=True)

    # 官方 C2C 配方：每层一个 C2CProjector（共享一个类，按 target layer 各一个）
    projectors = torch.nn.ModuleDict()
    for rl in full_layers:
        proj = create_projector(
            "C2CProjector", source_dim=128, target_dim=256,
            source_num_heads=8, target_num_heads=4,
            hidden_dim=args.hidden_dim, intermediate_dim=args.intermediate_dim,
            num_layers=args.num_layers, dropout=args.dropout,
            initial_temperature=1.0, final_temperature=0.001,
            anneal_steps=total_steps, dtype=torch.bfloat16)
        projectors[str(rl)] = proj.cuda()
    n_params = sum(p.numel() for p in projectors.parameters())
    print(f"[projector] {len(projectors)} C2CProjectors, trainable {n_params/1e6:.1f}M", flush=True)
    if args.load:
        sd = torch.load(args.load, map_location="cpu")
        projectors.load_state_dict(sd["projectors"])
        print(f"[load] {args.load}", flush=True)

    gate_p, other_p = [], []
    for name, p in projectors.named_parameters():
        (gate_p if "gate" in name else other_p).append(p)
    optimizer = torch.optim.AdamW([
        {"params": gate_p, "lr": args.lr},
        {"params": other_p, "lr": args.lr}], weight_decay=args.weight_decay)
    scheduler = get_scheduler("linear", optimizer=optimizer,
                              num_warmup_steps=int(args.warmup_ratio * total_steps),
                              num_training_steps=total_steps)

    def make_cache(ex, fuse=True):
        kv_meta = torch.load(KV_DIR / f"{ex['id']}.pt", map_location="cpu")
        sharer = {l: (kv_meta["kv"][l][0].cuda(), kv_meta["kv"][l][1].cuda()) for l in range(28, 36)}
        idx = ex["idx"].cuda(); w = ex["w"].cuda(); mask = ex["mask"].cuda()

        class FusingCache(DynamicCache):
            def __init__(self):
                super().__init__(config=text_cfg)
                self.done = set()

            def update(self, key_states, value_states, layer_idx, *extra, **kwargs):
                keys, values = super().update(key_states, value_states, layer_idx, *extra, **kwargs)
                if fuse and layer_idx in pairs and layer_idx not in self.done:
                    self.done.add(layer_idx)
                    sk, sv = sharer[pairs[layer_idx]]
                    T_r = keys.shape[2]
                    # align arrays are sized to full sequence; keys here length == T_r full
                    id_ = idx[:T_r]; w_ = w[:T_r].to(keys.dtype); m_ = mask[:T_r]
                    skf = sk[0].permute(1, 0, 2).reshape(sk.shape[2], -1).to(keys.dtype)
                    svf = sv[0].permute(1, 0, 2).reshape(sv.shape[2], -1).to(keys.dtype)
                    al_k = (skf[id_.clamp(min=0)] * w_.unsqueeze(-1)).sum(1)
                    al_v = (svf[id_.clamp(min=0)] * w_.unsqueeze(-1)).sum(1)
                    H = keys.shape[1]; D = keys.shape[-1]
                    src_k = al_k.view(T_r, 8, -1).permute(1, 0, 2).unsqueeze(0)
                    src_v = al_v.view(T_r, 8, -1).permute(1, 0, 2).unsqueeze(0)
                    proj = projectors[str(layer_idx)]
                    if fuse and torch.is_grad_enabled() and args.grad_ckpt:
                        from torch.utils.checkpoint import checkpoint
                        out_k, out_v = checkpoint(proj, (src_k, src_v), (keys, values),
                                                  use_reentrant=False)
                    else:
                        out_k, out_v = proj((src_k, src_v), (keys, values))
                    # 官方 RosettaModel 是写回 bf16 cache（copy_ 隐式转 dtype）；
                    # eval 时 projector 的 key_gate 是 float32，这里显式转回 cache dtype
                    out_k = out_k.to(keys.dtype); out_v = out_v.to(values.dtype)
                    mm = m_.view(1, 1, T_r, 1).to(out_k.dtype)
                    keys = keys + mm * (out_k - keys)
                    values = values + mm * (out_v - values)
                return keys, values
        c = FusingCache()
        return c

    def forward_one(ex, fuse=True):
        cache = make_cache(ex, fuse=fuse)
        ids_t = ex["full_ids"].unsqueeze(0).cuda()
        attn = torch.ones_like(ids_t)
        out = backbone(input_ids=ids_t, attention_mask=attn, cache=cache,
                       use_cache=True, return_dict=True)
        return out

    def readout(ex, fuse=True):
        with torch.no_grad():
            cache = make_cache(ex, fuse=fuse)
            ids_t = ex["full_ids"][:ex["prompt_len"]].unsqueeze(0).cuda()
            out = backbone(input_ids=ids_t, attention_mask=torch.ones_like(ids_t),
                           cache=cache, use_cache=True, return_dict=True)
            slot = out.last_hidden_state[0, -1].to(head.weight.device)
            logits = head(slot).float()[label_ids[:ex["n_choices"]].to(head.weight.device)]
            p = logits.softmax(-1).cpu()
            return int(p.argmax()), float(p.max()), p.tolist()

    def evaluate(ids_list, fuse=True):
        was_training = projectors.training
        projectors.eval()
        rows = []
        for sid in ids_list:
            ex = examples[sid]
            pred, conf, probs = readout(ex, fuse=fuse)
            rows.append({"id": sid, "gold": ex["gold"], "pred": pred, "conf": conf})
        n = max(1, len(rows))
        acc = sum(r["pred"] == r["gold"] for r in rows) / n
        confs = [r["conf"] for r in rows]; corrs = [int(r["pred"] == r["gold"]) for r in rows]
        brier = sum((c - y) ** 2 for c, y in zip(confs, corrs)) / n
        eb = [0.0] * 10; cnt = [0] * 10
        for c, y in zip(confs, corrs):
            b = min(int(c * 10), 9); eb[b] += y; cnt[b] += 1
        ece = sum(abs(eb[b] / cnt[b] - (b + 0.5) / 10) * cnt[b] / n for b in range(10) if cnt[b])
        if was_training:
            projectors.train()
        return {"acc": round(100 * acc, 2), "conf": round(sum(confs) / n, 4),
                "brier": round(brier, 4), "ece": round(ece, 4), "n": len(rows)}

    results = {"splits": {"train": len(train_ids), "val": len(val_ids), "test": len(test_ids)},
               "params_m": round(n_params / 1e6, 1)}
    if args.eval_only:
        print("[eval] val text-only", evaluate(list(val_ids), fuse=False), flush=True)
        print("[eval] val fuse", evaluate(list(val_ids), fuse=True), flush=True)
        print("[eval] test text-only", evaluate(list(test_ids), fuse=False), flush=True)
        print("[eval] test fuse", evaluate(list(test_ids), fuse=True), flush=True)
        return

    if rank == 0:
        before = evaluate(list(val_ids), fuse=False)
        print("[before] val text-only", before, flush=True)
        results["before_val"] = before
    if args.smoke:
        # 也测一下 fuse 路径的梯度
        ex = examples[train_ids[0]]
        out = forward_one(ex, fuse=True)
        hidden = out.last_hidden_state[0]
        L = ex["prompt_len"]
        logits = head(hidden[L - 1:-1]).float()
        tgt = ex["labels"][L:].to(logits.device)
        loss = F.cross_entropy(logits, tgt)
        loss.backward()
        g = [p.grad for p in projectors.parameters() if p.grad is not None]
        print(f"[smoke] loss {loss.item():.4f} grad_tensors {len(g)} "
              f"grad_norm {sum(float(x.norm())**2 for x in g)**0.5:.4f}", flush=True)
        return

    model.train()
    shard_ids = train_ids[rank::ws] if ws > 1 else train_ids
    print(f"[shard] rank {rank}: {len(shard_ids)}/{len(train_ids)} 条", flush=True)
    global_step = 0
    need_per_ep = steps_per_epoch * args.accum
    for ep in range(1, args.epochs + 1):
        random.Random(args.seed + ep).shuffle(train_ids)
        shard_ids = train_ids[rank::ws] if ws > 1 else train_ids
        # 所有 rank 必须做相同数量的 optimizer step（否则 all_reduce 死锁）：
        # 不足补重复、超出截断到 steps_per_epoch * accum
        if len(shard_ids) < need_per_ep:
            shard_ids = (shard_ids * math.ceil(need_per_ep / max(1, len(shard_ids))))[:need_per_ep]
        else:
            shard_ids = shard_ids[:need_per_ep]
        t1 = time.time(); optimizer.zero_grad()
        acc_steps = 0; loss_sum = 0.0
        for j, sid in enumerate(shard_ids, 1):
            ex = examples[sid]
            out = forward_one(ex, fuse=True)
            hidden = out.last_hidden_state[0]
            L = ex["prompt_len"]
            logits = head(hidden[L - 1:-1]).float()
            tgt = ex["labels"][L:].to(logits.device)
            loss = F.cross_entropy(logits, tgt)
            (loss / args.accum).backward()
            loss_sum += loss.item(); acc_steps += 1
            if acc_steps == args.accum or j == len(shard_ids):
                if ws > 1 and dist is not None:
                    for p_ in projectors.parameters():
                        if p_.grad is not None:
                            dist.all_reduce(p_.grad, op=dist.ReduceOp.SUM)
                            p_.grad /= ws
                torch.nn.utils.clip_grad_norm_(list(projectors.parameters()), args.max_grad_norm)
                optimizer.step(); scheduler.step(); optimizer.zero_grad()
                global_step += 1
                for proj in projectors.values():
                    if hasattr(proj, "update_temperature"):
                        proj.update_temperature(global_step)
                acc_steps = 0
                if global_step % 20 == 0:
                    print(f"[train] ep {ep} step {global_step} ({j}/{len(train_ids)}) "
                          f"loss {loss_sum/max(1,args.accum):.3f} "
                          f"lr {scheduler.get_last_lr()[0]:.2e} "
                          f"({(time.time()-t1)/j:.2f}s/条)", flush=True)
                loss_sum = 0.0
        def eval_gather(ids_list, fuse):
            part = evaluate(ids_list[rank::ws], fuse=fuse) if ws == 1 or rank < len(ids_list) else {"n": 0}
            if ws > 1 and dist is not None:
                obj = [json.dumps(part)]
                gathered = [None] * ws
                dist.all_gather_object(gathered, obj[0])
                accs = [json.loads(g) for g in gathered]
                n_tot = sum(a.get("n", 0) for a in accs)
                merged = {"n": n_tot}
                for k in ("acc", "conf", "brier", "ece"):
                    vals = [(a[k], a.get("n", 0)) for a in accs if a.get("n", 0) > 0]
                    merged[k] = round(sum(v * n_ for v, n_ in vals) / max(1, n_tot), 4)
                return merged
            return part
        m_val0 = eval_gather(list(val_ids), False)
        m_val = eval_gather(list(val_ids), True)
        m_test0 = eval_gather(list(test_ids), False)
        m_test = eval_gather(list(test_ids), True)
        if rank == 0:
            print(f"[ep {ep}] val text {m_val0['acc']} fuse {m_val['acc']} | "
                  f"test text {m_test0['acc']} fuse {m_test['acc']}", flush=True)
            results[f"ep{ep}"] = {"val_text": m_val0, "val_fuse": m_val,
                                  "test_text": m_test0, "test_fuse": m_test}
            torch.save({"projectors": projectors.state_dict(), "args": vars(args),
                        "val": m_val, "test": m_test}, args.save)
            print(f"[save] -> {args.save}", flush=True)
            Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        if ws > 1 and dist is not None:
            dist.barrier()
    if rank == 0:
        print("[done]", flush=True)


if __name__ == "__main__":
    main()
