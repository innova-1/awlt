"""用训练好的锚点 + LoRA 权重评测：一次前向读出答案，同时统计延迟。

载体是 `train/anchor_distill.py` 存下的 checkpoint（锚点向量、标签增量、LoRA 权重）。
两个数据集口径不同，必须分开报：

  · MMAR：模型在它的训练部分上训过，只有**留出集**是干净的。--split heldout 给干净数，
    --split all 会把训练题也算进去（仅供对照，不可当结论）。
  · MMSU：完全没参与训练，是真正的域外测试。

用法：
  python eval/eval_anchor.py --ckpt /ssd/yanjc/results/anchor/anchor_seed1.pt --data mmsu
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

from adapters import Salmonn2Adapter  # noqa: E402
from readout import LETTERS, resolve_label_ids  # noqa: E402

META = "/ssd/yanjc/Data/audio/mmar/meta/MMAR-meta.json"
AUDIO_ROOT = "/ssd/yanjc/Data/audio/mmar/extract"
MMSU_ROOT = "/ssd/yanjc/Data/audio/mmsu"
ANCHOR = "<|answer|>"


class EvalEmbedding(torch.nn.Module):
    """推理用：锚点行是固定张量，不需要梯度。"""

    def __init__(self, weight, anchor_id, anchor_vec):
        super().__init__()
        self.weight = weight
        self.anchor_id = anchor_id
        self.anchor_vec = anchor_vec

    def forward(self, ids):
        out = torch.nn.functional.embedding(ids, self.weight)
        mask = (ids == self.anchor_id)
        if mask.any():
            # checkpoint 载入的张量在 CPU 上，必须显式搬到 out 所在设备
            v = self.anchor_vec.to(device=out.device, dtype=out.dtype).view(1, 1, -1)
            out = torch.where(mask.unsqueeze(-1), v, out)
        return out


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


def load_mmar_split(which: str) -> list[dict]:
    sys.path.insert(0, str(ROOT / "eval"))
    from mmar_data import load_mmar

    samples = [s for s in load_mmar(META, AUDIO_ROOT) if len(s.choices) == 4]
    samples = [s for s in samples if gold_index(s.choices, s.answer) is not None]
    rows = [{"id": s.id, "audio": s.audio, "question": s.question,
             "choices": s.choices, "gold": gold_index(s.choices, s.answer)} for s in samples]
    if which == "all":
        return rows
    groups = sorted({video_id(r["id"]) for r in rows})
    random.seed(0)                      # 与训练脚本一致：split-seed=0
    random.shuffle(groups)
    n_test = max(1, int(len(groups) * 0.2))
    keep = set(groups[:n_test])
    return [r for r in rows if video_id(r["id"]) in keep]


def load_mmsu(limit: int | None) -> list[dict]:
    path = Path(MMSU_ROOT) / "manifest.jsonl"
    rows = []
    for line in path.open(encoding="utf-8"):
        r = json.loads(line)
        g = gold_index(r["choices"], r["answer"])
        if g is None or not Path(r["audio"]).exists():
            continue
        rows.append({"id": r["id"], "audio": r["audio"], "question": r["question"],
                     "choices": r["choices"], "gold": g})
        if limit and len(rows) >= limit:
            break
    return rows


def render(question: str, choices: list[str]) -> str:
    opts = [f"({LETTERS[i]}) {c}" for i, c in enumerate(choices)]
    return (f"{question}\n" + "\n".join(opts) +
            "\n\nAnswer with the option's letter and its full text.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default="/ssd/yanjc/models/SALMONN-2-8B")
    ap.add_argument("--ckpt", default="/ssd/yanjc/results/anchor/anchor_seed1.pt")
    ap.add_argument("--data", choices=["mmar", "mmsu"], required=True)
    ap.add_argument("--split", choices=["heldout", "all"], default="heldout")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dump", default=None, help="逐题预测落盘，便于和基线做配对检验")
    ap.add_argument("--no-anchor", action="store_true",
                    help="评测用 --no-anchor 训练的学生：不接 <|answer|>，直接读 assistant 轮末尾")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    rows = load_mmar_split(args.split) if args.data == "mmar" else load_mmsu(args.limit)
    print(f"[data] {args.data}/{args.split}: {len(rows)} 条", flush=True)

    adapter = Salmonn2Adapter(args.model_path, device=args.device, dtype="bfloat16")
    adapter.load()

    tok = adapter.processor.tokenizer
    if ANCHOR not in tok.get_vocab():
        tok.add_special_tokens({"additional_special_tokens": [ANCHOR]})
        adapter.model.resize_token_embeddings(len(tok))
    anchor_id = tok.convert_tokens_to_ids(ANCHOR)
    label_ids = resolve_label_ids(tok, 4)

    if ck.get("lora_r", 0) > 0 and ck.get("lora"):
        from peft import LoraConfig, get_peft_model
        cfg = LoraConfig(r=ck["lora_r"], lora_alpha=2 * ck["lora_r"],
                         target_modules=["q_proj"], bias="none", task_type="CAUSAL_LM")
        adapter.model.base_llm = get_peft_model(adapter.model.base_llm, cfg)
        missing, unexpected = adapter.model.base_llm.load_state_dict(ck["lora"], strict=False)
        print(f"[lora] 载入 {len(ck['lora'])} 个张量；缺失 {len(missing)}，多余 {len(unexpected)}",
              flush=True)

    for p in adapter.model.parameters():
        p.requires_grad_(False)
    emb = adapter.model.get_input_embeddings()
    adapter.model.set_input_embeddings(
        EvalEmbedding(emb.weight.detach(), anchor_id, ck["anchor_vec"].to(emb.weight.dtype)))
    delta = ck["delta"].to(adapter.model.base_llm.device)

    ok = 0
    secs = []
    confs = []
    preds = []
    with torch.inference_mode():
        for i, r in enumerate(rows, 1):
            t0 = time.time()
            inputs = adapter.build_inputs(r["audio"], render(r["question"], r["choices"]))
            ids, attn = inputs["input_ids"], inputs["attention_mask"]
            if not args.no_anchor:
                anc = torch.tensor([[anchor_id]], dtype=ids.dtype, device=ids.device)
                ids = torch.cat([ids, anc], dim=1)
                attn = torch.cat([attn, torch.ones_like(anc)], dim=1)
            inputs = {k: v.to(args.device) for k, v in inputs.items() if hasattr(v, "to")}
            out = adapter.model(input_ids=ids.to(args.device), attention_mask=attn.to(args.device),
                                audio_features=inputs["audio_features"],
                                audio_lengths=inputs["audio_lengths"],
                                audio_counts=inputs["audio_counts"])
            logits = out.logits[0, -1, :][label_ids].float() + delta
            probs = torch.softmax(logits, dim=-1)
            secs.append(time.time() - t0)
            pred = int(probs.argmax())
            ok += pred == r["gold"]
            confs.append(float(probs.max()))
            preds.append({"id": r["id"], "pred": pred, "gold": r["gold"],
                          "conf": float(probs.max())})
            if i % 100 == 0:
                print(f"  {i}/{len(rows)} ...", flush=True)

    n = len(rows)
    s = sorted(secs)
    acc = ok / n
    print(f"\n=== {args.data}/{args.split}  n={n}")
    print(f"  准确率 {100*acc:.2f}%   平均置信 {100*statistics.fmean(confs):.1f}%")
    if args.dump:
        Path(args.dump).write_text(json.dumps(preds, ensure_ascii=False), encoding="utf-8")
        print(f"  [dump] -> {args.dump}")
    print(f"  单题 均值 {1000*statistics.fmean(secs):.0f} ms  中位 {1000*statistics.median(secs):.0f} ms  "
          f"P95 {1000*s[min(n-1, int(0.95*n))]:.0f} ms   全量 {sum(secs)/60:.1f} min")


if __name__ == "__main__":
    main()
