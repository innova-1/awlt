"""探针：Qwen3.5-9B 能否加载、"thinking" 是否真的可用。

这一步替代不了 MMMU 上的决策实验，只回答两个前置问题：
  1. transformers 5.27 下权重能不能正常加载并前向；
  2. `enable_thinking=True` 时模型是否真的产出思考块（SALMONN-2 在这一步失败）。

用法：
  CUDA_VISIBLE_DEVICES=3 python eval/probes/probe_qwen35.py
"""

from __future__ import annotations

import argparse

MODEL = "/ssd/common/LLMs/Qwen3.5-9B"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default=MODEL)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    args = ap.parse_args()

    import torch
    from transformers import AutoProcessor

    try:
        from transformers import AutoModelForImageTextToText as AutoModel
        print("[load] 使用 AutoModelForImageTextToText")
    except ImportError:
        from transformers import Qwen3_5ForConditionalGeneration as AutoModel
        print("[load] 使用 Qwen3_5ForConditionalGeneration")

    # local_files_only=True：本地权重齐全时别去连 hub，
    # 否则 from_pretrained 会在代理下卡住（实测 11 分钟无进展）。
    print("[load] 加载 processor ...", flush=True)
    proc = AutoProcessor.from_pretrained(args.model_path, local_files_only=True)
    print("[load] processor 就绪，加载权重 ...", flush=True)
    model = AutoModel.from_pretrained(
        args.model_path, dtype=torch.bfloat16, device_map=args.device,
        local_files_only=True,
    ).eval()
    print("[load] 权重加载完成", flush=True)

    tok = proc.tokenizer if hasattr(proc, "tokenizer") else proc
    print(f"[tok] vocab={len(tok)}  pad={tok.pad_token!r}  eos={tok.eos_token!r}")

    # 标签 token 是否是单 token（首 token 读出的前提）
    for ch in "ABCD":
        ids = tok.encode(ch, add_special_tokens=False)
        print(f"[tok] {ch!r} -> {ids}  单token={len(ids) == 1}")

    question = (
        "Question: Which instrument is playing the melody?\n"
        "Options:\n(A) violin\n(B) flute\n(C) piano\n(D) cello\n"
        "The correct answer is ("
    )

    for enable in (False, True):
        messages = [{"role": "user", "content": question}]
        text = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=enable,
        )
        inputs = tok(text, return_tensors="pt").to(args.device)
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=args.max_new_tokens,
                                 do_sample=False)
        gen = out[0, inputs["input_ids"].shape[1]:]
        decoded = tok.decode(gen, skip_special_tokens=False)

        # transformers 5.x 的 thinking 可能用 思考 标签而不是 think
        has_think = any(k in decoded for k in ("think", "思考", "reasoning"))
        print(f"\n=== enable_thinking={enable}  生成 {gen.shape[0]} token  "
              f"含思考标记={has_think}")
        print("  " + decoded[:700].replace("\n", "\n  "))


if __name__ == "__main__":
    main()
