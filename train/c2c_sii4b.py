"""C2C-lite fuser：SALMONN-2-8B 音频 KV → SII-Decision-4B 的多模态决策模型。

Receiver : SII-Decision-4B（Qwen3.5-4B 混合架构：32 层，仅 8 层 full_attention 有标准 KV，
           layer_idx = 3,7,11,15,19,23,27,31；KV 形状 [1, 4 heads, T, 256]）。
Sharer   : SALMONN-2-8B（Qwen3-8B，36 层 full_attention；KV [1, 8, T_s, 128]）。
          terminal alignment：receiver 8 个 full 层 ↔ sharer 最后 8 层 (28..35)。
Fuser    : 每层每 K/V 一个低秩投影 + 可学习 gate（残差式加到 receiver KV 上）。
对齐     : 两种 tokenizer 对同一段文本（question / 各选项 / 答案前缀）做字符级重叠对齐；
          模板 token 不对齐（delta=0）。

用法（需要 qwen35 环境，transformers 5.x；KV 来自 /home/yanjc/awlt_results/kv_mmar）：
  CUDA_VISIBLE_DEVICES=0 /ssd/yanjc/envs/qwen35/bin/python train/c2c_sii4b.py --smoke
  CUDA_VISIBLE_DEVICES=0 /ssd/yanjc/envs/qwen35/bin/python train/c2c_sii4b.py --epochs 10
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

from mmar_data import load_mmar  # noqa: E402

META = "/ssd/yanjc/Data/audio/mmar/meta/MMAR-meta.json"
AUDIO_ROOT = "/ssd/yanjc/Data/audio/mmar/extract"
SII_MODEL = "/ssd/yanjc/models/SII-Decision-4B-LoRA"
SALMONN_TOK = "/ssd/yanjc/models/SALMONN-2-8B"
KV_DIR = "/home/yanjc/awlt_results/kv_mmar/kv"
CHAINS = "/home/yanjc/awlt_results/kv_mmar/chain_rows.json"
LETTERS = "ABCDEF"
CUE = "The correct answer is ("


def video_id(sid):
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


# ---------------- prompts & alignment ----------------

def sii_body_spans(s):
    """返回 (body 文本, 各对齐片段的 [start,end) body 内坐标)。

    片段 = question、各选项 desc、答案前缀。body 必须与 build_sii 完全一致。
    """
    head = f"State:\n\nQuestion: {s.question}\nOptions:\n"
    pieces = []
    qs = len("State:\n\nQuestion: ")
    pieces.append((qs, qs + len(s.question)))
    body = head
    for i, c in enumerate(s.choices):
        L = LETTERS[i]
        prefix = f"({L}) {L}: "
        start = len(body) + len(prefix)
        pieces.append((start, start + len(c)))
        body += prefix + c + ("\n" if i < len(s.choices) - 1 else "")
    return body, pieces


def sal_instr_spans(s):
    instr = f"Question: {s.question}\nOptions:\n"
    pieces = [(len("Question: "), len("Question: ") + len(s.question))]
    for i, c in enumerate(s.choices):
        L = LETTERS[i]
        prefix = f"({L}) "
        start = len(instr) + len(prefix)
        pieces.append((start, start + len(c)))
        instr += prefix + c + ("\n" if i < len(s.choices) - 1 else "")
    instr += "\n" + CUE
    cs = instr.rfind(CUE)
    pieces.append((cs, cs + len(CUE)))
    return instr, pieces


def make_sii_prompt(sii_tok, s):
    body, _ = sii_body_spans(s)
    p = sii_tok.apply_chat_template(
        [{"role": "user", "content": body}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False) + CUE
    return p


def build_example(sii_tok, sal_tok, s, n_sal_layers=8):
    """构造一题的 receiver 输入 + 对齐表 + 需要读取的 sharer KV 层。"""
    body, sii_pieces = sii_body_spans(s)
    sii_prompt = sii_tok.apply_chat_template(
        [{"role": "user", "content": body}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False) + CUE
    enc = sii_tok(sii_prompt, add_special_tokens=False, return_offsets_mapping=True)
    r_ids = enc["input_ids"]; r_off = enc["offset_mapping"]
    body_start = sii_prompt.find(body)

    instr, sal_pieces = sal_instr_spans(s)
    sal_rendered = sal_tok.apply_chat_template(
        [{"role": "user", "content": "<audio>" + instr}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False)
    sal_rendered = sal_rendered.replace("<audio>", "<|vision_start|><|vision_end|>")
    e2 = sal_tok(sal_rendered, add_special_tokens=False, return_offsets_mapping=True)
    s_ids = e2["input_ids"]; s_off = e2["offset_mapping"]
    instr_start = sal_rendered.find(instr)
    vs = s_ids.index(151652)

    kv_path = Path(KV_DIR) / f"{s.id.replace('/', '_')}.pt"
    legacy = torch.load(kv_path, map_location="cpu")
    T_s = int(legacy[0][0].shape[2])
    L_audio = T_s - len(s_ids)
    assert L_audio > 0, (T_s, len(s_ids))

    def expand(j):
        return j if j <= vs else j + L_audio

    T_r = len(r_ids)
    contrib = [[] for _ in range(T_r)]
    for (rs, re), (ss, se) in zip(sii_pieces, sal_pieces):
        assert re - rs == se - ss
        for i, (a, b) in enumerate(r_off):
            lo = max(a, rs); hi = min(b, re)
            if hi <= lo:
                continue
            sal_lo = ss + (lo - rs); sal_hi = ss + (hi - rs)
            for j, (sa, sb) in enumerate(s_off):
                ov = min(sb, sal_hi) - max(sa, sal_lo)
                if ov > 0:
                    contrib[i].append((expand(j), ov))
    K = 4
    idx = torch.full((T_r, K), -1, dtype=torch.long)
    w = torch.zeros((T_r, K), dtype=torch.float32)
    for i, cs in enumerate(contrib):
        if not cs:
            continue
        # 同一 sharer 位置合并
        agg = {}
        for pos, wt in cs:
            agg[pos] = agg.get(pos, 0) + wt
        top = sorted(agg.items(), key=lambda x: -x[1])[:K]
        tot = sum(v for _, v in top)
        for k, (pos, wt) in enumerate(top):
            idx[i, k] = pos; w[i, k] = wt / tot
    aligned_tokens = int((idx[:, 0] >= 0).sum())
    return {"id": s.id, "r_ids": r_ids, "s_ids_len": len(s_ids), "T_s": T_s,
            "aligned": aligned_tokens, "idx": idx, "w": w,
            "n_choices": len(s.choices), "gold": s.choices.index(s.answer) if s.answer in s.choices else -1,
            "sal_layers": list(range(36 - n_sal_layers, 36)),
            "_legacy": legacy}


# ---------------- cache / fuser ----------------

class C2CFuser(nn.Module):
    def __init__(self, pairs, r_dim=1024, s_dim=1024, rank=64):
        super().__init__()
        self.pairs = pairs
        self.proj_k = nn.ModuleDict()
        self.proj_v = nn.ModuleDict()
        self.gate_k = nn.ParameterDict()
        self.gate_v = nn.ParameterDict()
        for rl in pairs:
            for name, proj in (("k", "proj_k"), ("v", "proj_v")):
                m = nn.Sequential(nn.Linear(s_dim, rank, bias=False), nn.SiLU(),
                                  nn.Linear(rank, r_dim, bias=False))
                nn.init.zeros_(m[-1].weight)
                getattr(self, proj)[str(rl)] = m
            self.gate_k[str(rl)] = nn.Parameter(torch.tensor(0.0))
            self.gate_v[str(rl)] = nn.Parameter(torch.tensor(0.0))

    def delta(self, layer, al_k, al_v):
        dk = torch.sigmoid(self.gate_k[str(layer)]) * self.proj_k[str(layer)](al_k)
        dv = torch.sigmoid(self.gate_v[str(layer)]) * self.proj_v[str(layer)](al_v)
        return dk, dv


def make_fusing_cache(base_cache_cls, config, fuser, sharer_kv, align, fuse=True):
    class FusingCache(base_cache_cls):
        def __init__(self):
            super().__init__(config=config)
            self.fuser = fuser
            self.sharer_kv = sharer_kv
            self.align = align
            self.fuse = fuse
            self.done = set()

        def update(self, key_states, value_states, layer_idx, *args, **kwargs):
            keys, values = super().update(key_states, value_states, layer_idx, *args, **kwargs)
            if self.fuse and layer_idx in self.fuser.pairs and layer_idx not in self.done:
                self.done.add(layer_idx)
                sk, sv = self.sharer_kv[self.fuser.pairs[layer_idx]]  # [1,8,T_s,128] bf16 on device
                idx = self.align["idx"].to(keys.device)
                w = self.align["w"].to(keys.device)
                T_r = keys.shape[2]; H = keys.shape[1]; D = keys.shape[-1]
                skf = sk[0].float().permute(1, 0, 2).reshape(sk.shape[2], -1)
                svf = sv[0].float().permute(1, 0, 2).reshape(sv.shape[2], -1)
                al_k = (skf[idx.clamp(min=0)] * w.unsqueeze(-1)).sum(1)
                al_v = (svf[idx.clamp(min=0)] * w.unsqueeze(-1)).sum(1)
                dk, dv = self.fuser.delta(layer_idx, al_k, al_v)
                kf = keys[0].float().permute(1, 0, 2).reshape(T_r, -1) + dk
                vf = values[0].float().permute(1, 0, 2).reshape(T_r, -1) + dv
                keys = kf.reshape(T_r, H, D).permute(1, 0, 2).unsqueeze(0).to(keys.dtype)
                values = vf.reshape(T_r, H, D).permute(1, 0, 2).unsqueeze(0).to(values.dtype)
            return keys, values

    return FusingCache()


# ---------------- metrics ----------------

def calib_acc(rows):
    n = len(rows)
    ok = sum(r["pred"] == r["gold"] for r in rows) / n
    confs = [r["conf"] for r in rows]; corrs = [int(r["pred"] == r["gold"]) for r in rows]
    brier = sum((c - y) ** 2 for c, y in zip(confs, corrs)) / n
    eb = [0.0] * 10; cnt = [0] * 10
    for c, y in zip(confs, corrs):
        b = min(int(c * 10), 9); eb[b] += y; cnt[b] += 1
    ece = sum(abs(eb[b] / cnt[b] - (b + 0.5) / 10) * cnt[b] / n for b in range(10) if cnt[b])
    return {"acc": round(100 * ok, 2), "conf": round(sum(confs) / n, 4),
            "brier": round(brier, 4), "ece": round(ece, 4), "n": n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save", default="/home/yanjc/awlt_results/c2c_sii4b_fuser.pt")
    ap.add_argument("--load", default=None)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--out", default="/home/yanjc/awlt_results/c2c_sii4b_results.json")
    args = ap.parse_args()

    torch.manual_seed(args.seed); random.seed(args.seed)
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
    from transformers.cache_utils import DynamicCache

    samples = load_mmar(META, AUDIO_ROOT, limit=args.limit)
    samples = [s for s in samples if 2 <= len(s.choices) <= 6]
    sii_tok = AutoTokenizer.from_pretrained(SII_MODEL)
    sal_tok = AutoTokenizer.from_pretrained(SALMONN_TOK, trust_remote_code=True)
    print(f"[data] {len(samples)} 题", flush=True)

    t0 = time.time()
    examples = []
    for i, s in enumerate(samples, 1):
        ex = build_example(sii_tok, sal_tok, s)
        if ex["gold"] < 0:
            continue
        examples.append(ex)
        if i % 100 == 0:
            print(f"[prep] {i}/{len(samples)} {time.time()-t0:.0f}s", flush=True)
    print(f"[prep] kept {len(examples)}; avg aligned tokens "
          f"{sum(e['aligned'] for e in examples)/len(examples):.1f}", flush=True)

    train_ids, val_ids, test_ids = split_ids(
        [type("S", (), {"id": e["id"]})() for e in examples], args.split_seed)
    ex_by_id = {e["id"]: e for e in examples}
    print(f"[split] train {len(train_ids)} val {len(val_ids)} test {len(test_ids)}", flush=True)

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
    print(f"[model] full_attention layers {full_layers} -> sharer {list(pairs.values())}", flush=True)

    fuser = C2CFuser(pairs, r_dim=text_cfg.num_key_value_heads * text_cfg.head_dim,
                     s_dim=1024, rank=args.rank).cuda()
    if args.load:
        sd = torch.load(args.load, map_location="cpu")
        fuser.load_state_dict(sd["fuser"])
        print(f"[load] {args.load}", flush=True)

    # CLS/标签 token
    from string import ascii_uppercase
    labels = [l for l in list(ascii_uppercase) + [a + b for a in ascii_uppercase for b in ascii_uppercase]
              if len(sii_tok.encode(l, add_special_tokens=False)) == 1][:255]
    label_ids = torch.tensor([sii_tok.encode(l, add_special_tokens=False)[0] for l in labels],
                             device=head.weight.device)

    def move_sharer(ex, layers):
        legacy = ex["_legacy"]
        return {l: (legacy[l][0].to("cuda", non_blocking=True),
                    legacy[l][1].to("cuda", non_blocking=True)) for l in layers}

    def run_forward(ex, fuse=True, need_logits=True):
        layers = ex["sal_layers"]
        skv = move_sharer(ex, layers) if fuse else {}
        cache = make_fusing_cache(DynamicCache, text_cfg, fuser, skv, ex, fuse=fuse)
        ids = torch.tensor([ex["r_ids"]], dtype=torch.long, device="cuda")
        attn = torch.ones_like(ids)
        out = backbone(input_ids=ids, attention_mask=attn, cache=cache,
                       use_cache=True, return_dict=True)
        slot = out.last_hidden_state[0, -1].to(head.weight.device)
        logits = head(slot).float()[label_ids]
        n = ex["n_choices"]
        probs = logits[:n].softmax(-1).cpu()
        return probs

    if args.smoke:
        ex = examples[0]
        p_fuse = run_forward(ex, fuse=True)
        p_no = run_forward(ex, fuse=False)
        print("[smoke] fuse", p_fuse.tolist(), "nofuse", p_no.tolist(),
              "gold", ex["gold"], "aligned", ex["aligned"], flush=True)
        # 校验 use_cache=True 无融合 vs use_cache=False 一致
        ids = torch.tensor([ex["r_ids"]], dtype=torch.long, device="cuda")
        with torch.inference_mode():
            o = backbone(input_ids=ids, attention_mask=torch.ones_like(ids),
                         use_cache=False, return_dict=True)
        slot = o.last_hidden_state[0, -1].to(head.weight.device)
        p0 = head(slot).float()[label_ids][:ex["n_choices"]].softmax(-1).cpu()
        print("[smoke] use_cache=False", p0.tolist(),
              "maxdiff", (p0 - p_no).abs().max().item(), flush=True)
        return

    params = [p for p in fuser.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)

    def evaluate(ids_list, fuse=True):
        rows = []
        with torch.no_grad():
            for sid in ids_list:
                ex = ex_by_id[sid]
                p = run_forward(ex, fuse=fuse)
                pred = int(p.argmax())
                rows.append({"id": sid, "gold": ex["gold"], "pred": pred,
                             "conf": float(p.max()), "probs": p.tolist()})
        return calib_acc(rows), rows

    results = {"splits": {"train": len(train_ids), "val": len(val_ids), "test": len(test_ids)}}
    m_val0, _ = evaluate(val_ids, fuse=False)
    m_test0, _ = evaluate(test_ids, fuse=False)
    print(f"[before] val {m_val0} test {m_test0}", flush=True)
    results["before"] = {"val": m_val0, "test": m_test0}
    if args.eval_only:
        m_val1, rv = evaluate(val_ids, fuse=True)
        m_test1, rt = evaluate(test_ids, fuse=True)
        print(f"[fuse] val {m_val1} test {m_test1}", flush=True)
        results["fuse"] = {"val": m_val1, "test": m_test1}
        Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        return

    best_val = -1.0
    for ep in range(1, args.epochs + 1):
        random.Random(args.seed + ep).shuffle(train_ids)
        fuser.train()
        t1 = time.time(); tot = 0.0
        for j, sid in enumerate(train_ids, 1):
            ex = ex_by_id[sid]
            p = run_forward(ex, fuse=True)
            loss = -torch.log(p[ex["gold"]].clamp_min(1e-8))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            tot += float(loss)
            if j % 100 == 0:
                print(f"[train] ep {ep} {j}/{len(train_ids)} loss {tot/j:.3f} "
                      f"({(time.time()-t1)/j:.2f}s/条)", flush=True)
        m_val, _ = evaluate(val_ids, fuse=True)
        m_test, _ = evaluate(test_ids, fuse=True)
        print(f"[ep {ep}] val {m_val} test {m_test}", flush=True)
        results[f"ep{ep}"] = {"val": m_val, "test": m_test}
        if m_val["acc"] > best_val:
            best_val = m_val["acc"]
            torch.save({"fuser": fuser.state_dict(), "args": vars(args),
                        "val": m_val, "test": m_test}, args.save)
            print(f"[save] -> {args.save} (val {best_val})", flush=True)
        Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[done]", flush=True)


if __name__ == "__main__":
    main()
