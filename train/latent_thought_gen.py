"""COCONUT 式隐空间思考 → 模型自己生成答案（先 thought，再 answer）。

与 train/latent_thought.py 的区别：
  · 旧版：thought 隐状态 → 用 W_label + delta 读出 4 选 1 概率，**不生成答案**；
  · 本版：thought 之后接 gold 答案的 token 嵌入做 teacher forcing，
    CE 只算在答案 token 上——模型自己出 answer token 和答案文本（如 "(D) Parrot" + <|im_end|>）；
  · 评测时贪心生成答案，按官方 string_match 判分。

流程：
  emb0 = prepare_multimodal_inputs(prompt)            # [1, T, D]
  for k in 1..R:  h_k = model(prompt + h_1..h_{k-1}) 的末位后归一化隐状态
                  把 h_k 当作下一个位置的输入嵌入（连续 thought token，序列增长 1）
  emb = [emb0, h_1..h_R, embed(gold_answer_tokens)]
  CE 只在 answer token 上；梯度沿 thought 链回传
  可训练：LoRA(q_proj, r=4)

用法（单折 fold0，与 loop / latent_thought 的 fold0 切分相同）：
  CUDA_VISIBLE_DEVICES=4 python train/latent_thought_gen.py --n-folds 5 --fold 0
  # 对照：无 thought，直接答案 CE
  CUDA_VISIBLE_DEVICES=4 python train/latent_thought_gen.py --n-thought 0 --out .../latent_gen_nothought.pt
"""

from __future__ import annotations

import argparse
import importlib.util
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
from readout import LETTERS  # noqa: E402
from anchor_distill import gold_index, video_id, render  # noqa: E402
from loop_distill import make_test_groups  # noqa: E402
from normalize import normalize  # noqa: E402

META = "/ssd/yanjc/Data/audio/mmar/meta/MMAR-meta.json"
AUDIO_ROOT = "/ssd/yanjc/Data/audio/mmar/extract"
OFFICIAL_SCRIPT = Path("/ssd/yanjc/Data/audio/mmar/meta/evaluation.py")


def load_official_match():
    spec = importlib.util.spec_from_file_location("mmar_official_eval", OFFICIAL_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.string_match


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default="/ssd/yanjc/models/SALMONN-2-8B")
    ap.add_argument("--out", default="/ssd/yanjc/results/anchor/latent_thought_gen_f0.pt")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--n-thought", type=int, default=4)
    ap.add_argument("--lora-r", type=int, default=4)
    ap.add_argument("--lora-lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-new-tokens", type=int, default=24)
    ap.add_argument("--no-checkpoint", action="store_true")
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    raw = [s for s in load_mmar(META, AUDIO_ROOT, limit=args.limit) if len(s.choices) == 4]
    samples = [s for s in raw if gold_index(s) is not None]
    tg = make_test_groups(samples, args.split_seed, args.test_frac, args.n_folds, args.fold)
    train = [s for s in samples if video_id(s.id) not in tg]
    test = [s for s in samples if video_id(s.id) in tg]
    print(f"[data] 训练 {len(train)} / 测试 {len(test)}  R={args.n_thought}  fold={args.fold}/{args.n_folds}",
          flush=True)

    adapter = Salmonn2Adapter(args.model_path, device=args.device, dtype="bfloat16")
    adapter.load()
    tok = adapter.processor.tokenizer
    eos_id = tok.eos_token_id

    for p in adapter.model.parameters():
        p.requires_grad_(False)

    from peft import LoraConfig, get_peft_model
    cfg = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r,
                     target_modules=["q_proj"], bias="none", task_type="CAUSAL_LM")
    adapter.model.base_llm = get_peft_model(adapter.model.base_llm, cfg)
    llm = adapter.model.base_llm
    base_lm = llm.base_model.model        # Qwen3ForCausalLM
    qmodel = base_lm.model                 # Qwen3Model
    if not args.no_checkpoint:
        base_lm.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
    try:
        llm.enable_input_require_grads()
    except Exception:
        pass
    llm.train()
    embed = qmodel.get_input_embeddings()

    captured = {}

    def hook(mod, inp, out):
        captured["h"] = out.last_hidden_state   # [1, L, D] post-norm

    qmodel.register_forward_hook(hook)

    ones = lambda n, mask: torch.ones(1, n, dtype=mask.dtype, device=mask.device)

    def prepare(s):
        inputs = adapter.build_inputs(s.audio, render(s.question, s.choices))
        ids = inputs["input_ids"].to(args.device)
        attn = inputs["attention_mask"].to(args.device)
        inp = {k: v.to(args.device) for k, v in inputs.items() if hasattr(v, "to")}
        prepared = adapter.model.prepare_multimodal_inputs(
            ids, attn, inp["audio_features"], inp["audio_lengths"], inp["audio_counts"])
        emb, mask = prepared[0], prepared[1]
        g = gold_index(s)
        ans_text = f"({LETTERS[g]}) {s.choices[g]}"
        ans_ids = tok.encode(ans_text, add_special_tokens=False) + [eos_id]
        return emb, mask, ans_ids

    def thought_prefix(emb, mask):
        for _ in range(args.n_thought):
            captured.clear()
            llm(inputs_embeds=emb, attention_mask=mask, use_cache=False, logits_to_keep=1)
            h = captured["h"][:, -1:, :].to(emb.dtype)
            emb = torch.cat([emb, h], dim=1)
            mask = torch.cat([mask, ones(1, mask)], dim=1)
        return emb, mask

    def train_loss(s):
        emb, mask, ans_ids = prepare(s)
        emb, mask = thought_prefix(emb, mask)
        a = len(ans_ids)
        ans_emb = embed(torch.tensor([ans_ids], device=args.device)).to(emb.dtype)
        full_emb = torch.cat([emb, ans_emb], dim=1)
        full_mask = torch.cat([mask, ones(a, mask)], dim=1)
        out = llm(inputs_embeds=full_emb, attention_mask=full_mask, use_cache=False,
                  logits_to_keep=a + 1)
        logits = out.logits[0, :a].float()          # 前 a 行预测 ans_ids[0..a-1]
        logp = F.log_softmax(logits, dim=-1)
        tgt = torch.tensor(ans_ids, device=args.device)
        return -logp[torch.arange(a, device=args.device), tgt].mean()

    params = [p for n, p in llm.named_parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lora_lr)

    t0 = time.time()
    losses = []
    step = 0
    for ep in range(args.epochs):
        random.shuffle(train)
        for i, s in enumerate(train, 1):
            loss = train_loss(s)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
            step += 1
            if i % 50 == 0:
                print(f"[train] ep {ep+1} {i}/{len(train)} loss={sum(losses[-50:])/50:.3f} "
                      f"{(time.time()-t0)/step:.2f}s/条 "
                      f"显存 {torch.cuda.max_memory_allocated()/2**30:.1f} GiB", flush=True)

    # ---------------- eval: greedy generation ----------------
    llm.eval()
    match = load_official_match()
    rows = []
    with torch.inference_mode():
        for i, s in enumerate(test, 1):
            emb, mask, _ = prepare(s)
            emb, mask = thought_prefix(emb, mask)
            gen = llm.generate(inputs_embeds=emb, attention_mask=mask,
                               max_new_tokens=args.max_new_tokens, do_sample=False,
                               eos_token_id=eos_id, pad_token_id=eos_id)
            text = tok.decode(gen[0], skip_special_tokens=True).strip()
            norm_text, meta = normalize(text, s.choices)
            g = gold_index(s)
            ok = int(match(s.answer, norm_text, s.choices))
            rows.append({"id": s.id, "gold": g, "text": text, "norm": norm_text,
                         "pred_letter": meta["pred_letter"], "correct": ok})
            if i <= 5:
                print(f"  [样例] {text!r} -> 字母 {meta['pred_letter']}  金标 {LETTERS[g]}", flush=True)
            if i % 25 == 0:
                print(f"  [eval] {i}/{len(test)}", flush=True)

    n = len(rows)
    acc = sum(r["correct"] for r in rows) / n
    letter_acc = sum(1 for r in rows if r["pred_letter"] == LETTERS[r["gold"]]) / n
    print(f"\n[eval] official string_match acc {100*acc:.2f}%  "
          f"letter acc {100*letter_acc:.2f}%  (n={n})", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "lora": {k: v.detach().cpu() for k, v in llm.state_dict().items() if "lora_" in k},
        "lora_r": args.lora_r, "n_thought": args.n_thought,
        "acc": acc, "letter_acc": letter_acc, "n_test": n, "args": vars(args),
    }, args.out)
    Path(str(args.out) + ".preds.json").write_text(
        json.dumps({"rows": rows, "acc": acc, "letter_acc": letter_acc, "args": vars(args)},
                   ensure_ascii=False), encoding="utf-8")
    print(f"[done] -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
