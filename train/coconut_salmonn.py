"""COCONUT 式显式→隐式思维链课程训练（SALMONN-2-8B，MMAR 4 选 1）。

借鉴 Hao et al. 2024《Training Large Language Models to Reason in a Continuous
Latent Space》：
  · stage 0：全显式 CoT SFT。题面（音频+问题+选项）之后接教师 CoT 文本 + 答案 token，
             CE 算在 CoT + 答案上；
  · stage k（k=1..K）：把 CoT 最后 k 个"步骤"（按段落切分）替换成 k 个连续 thought：
             上一个位置的末位隐状态直接作为下一个位置的输入嵌入（不经过语言 token），
             前面的显式步骤仍 teacher-forcing，CE 只算在显式步骤 + 答案上；
             每阶段重开优化器，逐步加长隐式部分。
  评测（每阶段结束在测试折上）：
    - prefix 模式：题面 + 教师显式前缀（前 m-k 步）+ k 个隐 thought → 贪心生成答案；
    - latent-only 模式（k>=1）：题面 + k 个隐 thought → 贪心生成答案（无教师前缀）；
    - stage 0 可选完整生成（题面 → CoT+答案，慢，用 --gen-full-limit 限制条数）。

数据：MMAR 有效 4 选 1 题（812）；教师链来自 Qwen3-8B+SALMONN KV 贪心生成
（`/home/yanjc/awlt_results/kv_mmar/chain_rows.json`）。训练默认只用
"链未截断且链读出答对" 的题（464 条，按 5 折切分，每折训练 ~371 条）。

用法（冒烟）：
  CUDA_VISIBLE_DEVICES=1 python train/coconut_salmonn.py --fold 0 --smoke \
      --out /ssd/yanjc/results/anchor/coconut_f0.pt
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import random
import re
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
from readout import LETTERS  # noqa: E402
from anchor_distill import gold_index, video_id  # noqa: E402
from loop_distill import make_test_groups  # noqa: E402
from normalize import normalize  # noqa: E402

META = "/ssd/yanjc/Data/audio/mmar/meta/MMAR-meta.json"
AUDIO_ROOT = "/ssd/yanjc/Data/audio/mmar/extract"
OFFICIAL_SCRIPT = Path("/ssd/yanjc/Data/audio/mmar/meta/evaluation.py")
CHAINS = "/home/yanjc/awlt_results/kv_mmar/chain_rows.json"


def load_official_match():
    spec = importlib.util.spec_from_file_location("mmar_official_eval", OFFICIAL_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.string_match


def render_cot(question, choices):
    opts = "\n".join(f"({LETTERS[i]}) {c}" for i, c in enumerate(choices))
    return (f"{question}\n{opts}\n\n"
            "Think step by step, then answer with the option's letter and its full text.")


_ANS_RE = re.compile(r"(?is)\n\s*\**\s*(?:final\s+)?answer\s*\**\s*[:\-]\s*.*$")
_OPT_LINE_RE = re.compile(r"^\**\s*\(?[A-J]\)?[\.\):]?\s")


def strip_answer(chain: str) -> str:
    """去掉 <think> 标记和末尾的 Answer 段，返回纯推理文本。"""
    t = chain.replace("<think>", "").replace("</think>", "").strip()
    m = _ANS_RE.search(t)
    if m:
        t = t[:m.start()].strip()
    else:
        paras = [p.strip() for p in re.split(r"\n\s*\n", t) if p.strip()]
        if paras and _OPT_LINE_RE.match(paras[-1]) and len(paras[-1]) < 140:
            t = "\n\n".join(paras[:-1])
    return t


def segment_steps(text: str):
    """按段落切分推理步骤；只有一段时退化为按句子两两分组。"""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if len(paras) < 2:
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
        if len(sents) >= 2:
            paras = [" ".join(sents[i:i + 2]) for i in range(0, len(sents), 2)]
    return paras


def prepare_examples(samples, chains, tok, eos_id, max_cot_tokens,
                     require_correct=True, require_nontrunc=True):
    exs = {}
    sep = tok.encode("\n\n", add_special_tokens=False)
    for s in samples:
        r = chains.get(s.id)
        if r is None:
            continue
        g = gold_index(s)
        p = r["p"]
        pred = max(range(len(p)), key=lambda i: p[i])
        if require_correct and pred != g:
            continue
        if require_nontrunc and r.get("truncated"):
            continue
        reasoning = strip_answer(r["chain"])
        paras = segment_steps(reasoning)
        if not paras:
            continue
        step_ids = [tok.encode(x, add_special_tokens=False) + sep for x in paras]
        total = sum(len(x) for x in step_ids)
        while total > max_cot_tokens and len(step_ids) > 1:
            total -= len(step_ids[0])
            step_ids.pop(0)
        if len(step_ids[0]) > max_cot_tokens:
            step_ids[0] = step_ids[0][-max_cot_tokens:]
        ans_text = f"({LETTERS[g]}) {s.choices[g]}"
        ans_ids = tok.encode(ans_text, add_special_tokens=False) + [eos_id]
        exs[s.id] = {
            "id": s.id, "audio": s.audio, "gold": g,
            "steps": step_ids, "ans_ids": ans_ids,
            "prompt": render_cot(s.question, s.choices),
            "answer": s.answer, "choices": s.choices,
        }
    return exs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default="/ssd/yanjc/models/SALMONN-2-8B")
    ap.add_argument("--chains", default=CHAINS)
    ap.add_argument("--out", default="/ssd/yanjc/results/anchor/coconut_f0.pt")
    ap.add_argument("--stages", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--stage0-epochs", type=int, default=2)
    ap.add_argument("--stage-epochs", type=int, default=1)
    ap.add_argument("--lora-r", type=int, default=4)
    ap.add_argument("--lora-lr", type=float, default=1e-4)
    ap.add_argument("--answer-weight", type=float, default=1.0)
    ap.add_argument("--max-cot-tokens", type=int, default=768)
    ap.add_argument("--max-new-tokens", type=int, default=24)
    ap.add_argument("--gen-full-limit", type=int, default=0,
                    help="stage 0 完整生成评测的条数（0=不评）")
    ap.add_argument("--eval-latent-only", action="store_true", default=True)
    ap.add_argument("--no-eval", action="store_true")
    ap.add_argument("--train-all", action="store_true",
                    help="用全部可用样本训练（链答对+非截断），在全部 812 题上评测；"
                         "不做折切分，适合数据量少时充分利用训练集")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--init-from", default=None)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    raw = [s for s in load_mmar(META, AUDIO_ROOT) if len(s.choices) == 4]
    samples = [s for s in raw if gold_index(s) is not None]
    if args.limit:
        samples = samples[:args.limit]
    chains = json.loads(Path(args.chains).read_text())

    adapter = Salmonn2Adapter(args.model_path, device=args.device, dtype="bfloat16")
    adapter.load()
    tok = adapter.processor.tokenizer
    eos_id = tok.eos_token_id

    if args.train_all:
        train_ex = prepare_examples(samples, chains, tok, eos_id, args.max_cot_tokens,
                                    require_correct=True, require_nontrunc=True)
        test_ex = prepare_examples(samples, chains, tok, eos_id, args.max_cot_tokens,
                                   require_correct=False, require_nontrunc=False)
        print(f"[data] train-all: train_ex {len(train_ex)}/{len(samples)} "
              f"(链答对+非截断) test_ex {len(test_ex)}/{len(samples)} (全部)", flush=True)
    else:
        tg = make_test_groups(samples, args.split_seed, args.test_frac, args.n_folds, args.fold)
        train_s = [s for s in samples if video_id(s.id) not in tg]
        test_s = [s for s in samples if video_id(s.id) in tg]
        train_ex = prepare_examples(train_s, chains, tok, eos_id, args.max_cot_tokens,
                                    require_correct=True, require_nontrunc=True)
        test_ex = prepare_examples(test_s, chains, tok, eos_id, args.max_cot_tokens,
                                   require_correct=False, require_nontrunc=False)
        print(f"[data] fold {args.fold}/{args.n_folds} train_ex {len(train_ex)}/{len(train_s)} "
              f"test_ex {len(test_ex)}/{len(test_s)}", flush=True)
    train_ids = list(train_ex)
    test_ids = list(test_ex)
    if args.smoke:
        train_ids = train_ids[:12]
        test_ids = test_ids[:12]
        args.stages = [0, 1]
        args.stage0_epochs = 1
        args.stage_epochs = 1
    steps_hist = {}
    for i in train_ids:
        m = len(train_ex[i]["steps"])
        steps_hist[m] = steps_hist.get(m, 0) + 1
    print(f"[data] train steps/例: {dict(sorted(steps_hist.items()))}", flush=True)

    for p in adapter.model.parameters():
        p.requires_grad_(False)

    from peft import LoraConfig, get_peft_model
    cfg = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r,
                     target_modules=["q_proj"], bias="none", task_type="CAUSAL_LM")
    adapter.model.base_llm = get_peft_model(adapter.model.base_llm, cfg)
    llm = adapter.model.base_llm
    base_lm = llm.base_model.model
    qmodel = base_lm.model
    base_lm.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False})
    try:
        llm.enable_input_require_grads()
    except Exception:
        pass
    embed = qmodel.get_input_embeddings()

    if args.init_from:
        sd = torch.load(args.init_from, map_location="cpu", weights_only=False)
        lora_sd = sd.get("lora", sd)
        missing, unexpected = llm.load_state_dict(lora_sd, strict=False)
        print(f"[init] {args.init_from}: missing {len(missing)} unexpected {len(unexpected)}",
              flush=True)

    captured = {}

    def hook(mod, inp, out):
        captured["h"] = out.last_hidden_state

    qmodel.register_forward_hook(hook)

    def ones(n, ref):
        return torch.ones(1, n, dtype=ref.dtype, device=ref.device)

    def prepare_prompt(ex):
        inputs = adapter.build_inputs(ex["audio"], ex["prompt"])
        ids = inputs["input_ids"].to(args.device)
        attn = inputs["attention_mask"].to(args.device)
        inp = {k: v.to(args.device) for k, v in inputs.items() if hasattr(v, "to")}
        prepared = adapter.model.prepare_multimodal_inputs(
            ids, attn, inp["audio_features"], inp["audio_lengths"], inp["audio_counts"])
        return prepared[0], prepared[1]

    def split_example(ex, k):
        steps = ex["steps"]
        m = len(steps)
        k_eff = min(k, m)
        exp_ids = [t for st in steps[:m - k_eff] for t in st]
        return exp_ids, k_eff, ex["ans_ids"]

    def run_loss(ex, k):
        emb, mask = prepare_prompt(ex)
        exp_ids, k_eff, ans_ids = split_example(ex, k)
        E, A = len(exp_ids), len(ans_ids)
        tgt_e = torch.tensor(exp_ids, device=args.device) if E else None
        tgt_a = torch.tensor(ans_ids, device=args.device)
        loss_exp = None
        if k_eff == 0:
            seq = exp_ids + ans_ids
            e = embed(torch.tensor([seq], device=args.device)).to(emb.dtype)
            emb_f = torch.cat([emb, e], dim=1)
            mask_f = torch.cat([mask, ones(len(seq), mask)], dim=1)
            out = llm(inputs_embeds=emb_f, attention_mask=mask_f, use_cache=False,
                      logits_to_keep=len(seq) + 1)
            logits = out.logits[0, :len(seq)].float()
            if E:
                loss_exp = F.cross_entropy(logits[:E], tgt_e)
            loss_ans = F.cross_entropy(logits[E:], tgt_a)
        else:
            emb_cur, mask_cur = emb, mask
            if E:
                e = embed(torch.tensor([exp_ids], device=args.device)).to(emb.dtype)
                emb_cur = torch.cat([emb_cur, e], dim=1)
                mask_cur = torch.cat([mask_cur, ones(E, mask)], dim=1)
                out = llm(inputs_embeds=emb_cur, attention_mask=mask_cur, use_cache=False,
                          logits_to_keep=E + 1)
                loss_exp = F.cross_entropy(out.logits[0, :E].float(), tgt_e)
            else:
                out = llm(inputs_embeds=emb_cur, attention_mask=mask_cur, use_cache=False,
                          logits_to_keep=1)
            h = captured["h"][:, -1:, :].to(emb.dtype)
            emb_cur = torch.cat([emb_cur, h], dim=1)
            mask_cur = torch.cat([mask_cur, ones(1, mask)], dim=1)
            for _ in range(1, k_eff):
                out = llm(inputs_embeds=emb_cur, attention_mask=mask_cur, use_cache=False,
                          logits_to_keep=1)
                h = captured["h"][:, -1:, :].to(emb.dtype)
                emb_cur = torch.cat([emb_cur, h], dim=1)
                mask_cur = torch.cat([mask_cur, ones(1, mask)], dim=1)
            e = embed(torch.tensor([ans_ids], device=args.device)).to(emb.dtype)
            emb_f = torch.cat([emb_cur, e], dim=1)
            mask_f = torch.cat([mask_cur, ones(A, mask)], dim=1)
            out = llm(inputs_embeds=emb_f, attention_mask=mask_f, use_cache=False,
                      logits_to_keep=A + 1)
            loss_ans = F.cross_entropy(out.logits[0, :A].float(), tgt_a)
        if loss_exp is None:
            return loss_ans
        w_e = E * 1.0
        w_a = A * args.answer_weight
        return (loss_exp * w_e + loss_ans * w_a) / (w_e + w_a)

    @torch.inference_mode()
    def gen_answer(ex, k, use_prefix=True, max_new=None):
        emb, mask = prepare_prompt(ex)
        if use_prefix:
            exp_ids, k_eff, _ = split_example(ex, k)
        else:
            exp_ids, k_eff = [], min(k, len(ex["steps"]))
        emb_cur, mask_cur = emb, mask
        if exp_ids:
            e = embed(torch.tensor([exp_ids], device=args.device)).to(emb.dtype)
            emb_cur = torch.cat([emb_cur, e], dim=1)
            mask_cur = torch.cat([mask_cur, ones(len(exp_ids), mask)], dim=1)
        for _ in range(k_eff):
            llm(inputs_embeds=emb_cur, attention_mask=mask_cur, use_cache=False,
                logits_to_keep=1)
            h = captured["h"][:, -1:, :].to(emb.dtype)
            emb_cur = torch.cat([emb_cur, h], dim=1)
            mask_cur = torch.cat([mask_cur, ones(1, mask)], dim=1)
        gen = llm.generate(inputs_embeds=emb_cur, attention_mask=mask_cur,
                           max_new_tokens=max_new or args.max_new_tokens,
                           do_sample=False, eos_token_id=eos_id, pad_token_id=eos_id)
        return tok.decode(gen[0], skip_special_tokens=True).strip()

    def evaluate(stage, match):
        llm.eval()
        out = {"stage": stage, "n": len(test_ids)}
        modes = [("prefix", True)]
        if stage >= 1 and args.eval_latent_only:
            modes.append(("latent_only", False))
        for name, use_prefix in modes:
            ok = 0
            rows = []
            for i, sid in enumerate(test_ids):
                ex = test_ex[sid]
                text = gen_answer(ex, stage, use_prefix=use_prefix)
                norm_text, meta = normalize(text, ex["choices"])
                correct = int(match(ex["answer"], norm_text, ex["choices"]))
                ok += correct
                rows.append({"id": sid, "gold": ex["gold"], "text": text,
                             "pred_letter": meta["pred_letter"], "correct": correct})
                if (i + 1) % 25 == 0:
                    print(f"  [eval s{stage} {name}] {i+1}/{len(test_ids)} "
                          f"acc {100*ok/(i+1):.1f}%", flush=True)
            acc = ok / max(1, len(rows))
            out[name] = {"acc": acc, "n": len(rows), "rows": rows}
            msg = f"[eval] stage {stage} {name}: acc {100*acc:.2f}% (n={len(rows)})"
            if args.train_all:
                tr_set = set(train_ids)
                ho = [r for r in rows if r["id"] not in tr_set]
                ins = [r for r in rows if r["id"] in tr_set]
                ho_acc = sum(r["correct"] for r in ho) / max(1, len(ho))
                in_acc = sum(r["correct"] for r in ins) / max(1, len(ins))
                out[name]["heldout_acc"] = round(ho_acc, 4)
                out[name]["insample_acc"] = round(in_acc, 4)
                msg += f" | heldout {100*ho_acc:.2f}% (n={len(ho)}) in-sample {100*in_acc:.2f}% (n={len(ins)})"
            print(msg, flush=True)
        if stage == 0 and args.gen_full_limit > 0:
            ok = 0
            rows = []
            for sid in test_ids[:args.gen_full_limit]:
                ex = test_ex[sid]
                text = gen_answer(ex, 0, use_prefix=False, max_new=384)
                norm_text, meta = normalize(text, ex["choices"])
                correct = int(match(ex["answer"], norm_text, ex["choices"]))
                ok += correct
                rows.append({"id": sid, "gold": ex["gold"], "text": text,
                             "pred_letter": meta["pred_letter"], "correct": correct})
            acc = ok / max(1, len(rows))
            out["full_gen"] = {"acc": acc, "n": len(rows), "rows": rows}
            print(f"[eval] stage 0 full_gen: acc {100*acc:.2f}% (n={len(rows)})", flush=True)
        llm.train()
        return out

    match = load_official_match()
    all_results = {"fold": args.fold, "stages": {}}
    t0 = time.time()
    for stage in args.stages:
        epochs = args.stage0_epochs if stage == 0 else args.stage_epochs
        ids_stage = list(train_ids)   # 短链样本用 k_eff=min(k,m) 全隐式处理
        if not ids_stage:
            print(f"[stage {stage}] 无可用样本，跳过", flush=True)
            continue
        llm.train()
        opt = torch.optim.AdamW([p for n, p in llm.named_parameters() if p.requires_grad],
                                lr=args.lora_lr)
        losses = []
        step = 0
        print(f"[stage {stage}] 样本 {len(ids_stage)} epochs {epochs}", flush=True)
        for ep in range(epochs):
            random.Random(args.seed + 100 * stage + ep).shuffle(ids_stage)
            t1 = time.time()
            for i, sid in enumerate(ids_stage, 1):
                loss = run_loss(train_ex[sid], stage)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for p in llm.parameters() if p.requires_grad], 1.0)
                opt.step()
                losses.append(float(loss.item()))
                step += 1
                if i % 20 == 0:
                    print(f"[train] stage {stage} ep {ep+1} {i}/{len(ids_stage)} "
                          f"loss {sum(losses[-20:])/20:.3f} "
                          f"{(time.time()-t1)/i:.2f}s/条 "
                          f"显存 {torch.cuda.max_memory_allocated()/2**30:.1f} GiB", flush=True)
        print(f"[stage {stage}] done loss {sum(losses[-50:])/max(1,len(losses[-50:])):.3f} "
              f"({time.time()-t0:.0f}s)", flush=True)

        ck = {
            "lora": {k: v.detach().cpu() for k, v in llm.state_dict().items() if "lora_" in k},
            "lora_r": args.lora_r, "stage": stage,
            "steps": stage, "args": vars(args),
        }
        out_ck = f"{args.out}.stage{stage}.pt"
        Path(out_ck).parent.mkdir(parents=True, exist_ok=True)
        if not args.no_eval:
            ev = evaluate(stage, match)
            ck["eval"] = {k: ({kk: vv for kk, vv in v.items() if kk != "rows"}
                              if isinstance(v, dict) else v) for k, v in ev.items()}
            all_results["stages"][str(stage)] = ev
            Path(f"{args.out}.eval.json").write_text(
                json.dumps(all_results, ensure_ascii=False), encoding="utf-8")
        torch.save(ck, out_ck)
        print(f"[save] -> {out_ck}", flush=True)
    print(f"[done] {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
