"""抽取基座 SALMONN-2 在全部 812 道 MMAR 四选一题上的末位隐状态与选项读出。

用于"隐空间思考"实验：冻结主干，取末位隐状态 h（post-norm, 4096 维），
训练一个小模块在 h 上迭代精炼，并从精炼后的 h 读出 A–D。

输出 torch.save：
  {"rows": [{id, gold, h (float16 4096), probs (4), fold}], "meta": {...}}
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "train"))

from adapters import Salmonn2Adapter  # noqa: E402
from mmar_data import load_mmar  # noqa: E402
from readout import resolve_label_ids  # noqa: E402
from anchor_distill import gold_index, render, video_id  # noqa: E402
from loop_distill import make_test_groups  # noqa: E402

META = "/ssd/yanjc/Data/audio/mmar/meta/MMAR-meta.json"
AUDIO_ROOT = "/ssd/yanjc/Data/audio/mmar/extract"
ANCHOR = "<|answer|>"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default="/ssd/yanjc/models/SALMONN-2-8B")
    ap.add_argument("--out", default="/ssd/yanjc/results/anchor/base_hidden.pt")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    raw = [s for s in load_mmar(META, AUDIO_ROOT) if len(s.choices) == 4]
    samples = [s for s in raw if gold_index(s) is not None]
    # fold 分配（与 loop/joint 5 折一致）
    id2fold = {}
    for f in range(5):
        tg = make_test_groups(samples, 0, 0.2, 5, f)
        for s in samples:
            if video_id(s.id) in tg:
                id2fold[s.id] = f
    print(f"[data] {len(samples)} 条", flush=True)

    adapter = Salmonn2Adapter(args.model_path, device=args.device, dtype="bfloat16")
    adapter.load()
    tok = adapter.processor.tokenizer
    label_ids = resolve_label_ids(tok, 4)
    qmodel = adapter.model.base_llm.model
    captured = {}

    def hook(mod, inp, out):
        captured["h"] = out.last_hidden_state[:, -1, :].detach().float().cpu()

    handle = qmodel.register_forward_hook(hook)

    rows = []
    with torch.inference_mode():
        for i, s in enumerate(samples, 1):
            inputs = adapter.build_inputs(s.audio, render(s.question, s.choices))
            ids, attn = inputs["input_ids"], inputs["attention_mask"]
            inputs = {k: v.to(args.device) for k, v in inputs.items() if hasattr(v, "to")}
            out = adapter.model(input_ids=ids.to(args.device),
                                attention_mask=attn.to(args.device),
                                audio_features=inputs["audio_features"],
                                audio_lengths=inputs["audio_lengths"],
                                audio_counts=inputs["audio_counts"],
                                use_cache=False, num_logits_to_keep=1)
            probs = torch.softmax(out.logits[0, -1, :][label_ids].float(), dim=-1).cpu()
            rows.append({"id": s.id, "gold": gold_index(s), "fold": id2fold[s.id],
                         "h": captured["h"][0].to(torch.float16), "probs": probs.tolist()})
            if i % 100 == 0:
                print(f"  {i}/{len(samples)}", flush=True)
    handle.remove()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"rows": rows, "meta": {"n": len(rows), "layers": None}}, args.out)
    print(f"[done] -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
