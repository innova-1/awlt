"""抽 MMAU-Pro 全量有效多选题的 SALMONN-2-8B KV（仅最后 8 层，供 C2C fuser 用）。

运行环境：awlt（transformers 4.57.6，SALMONN 自定义代码）。
每题的 SALMONN 输入：
  prompt = <audio>*n + "Question: ...\\nOptions:\\n(A) ...\\n...\\nThe correct answer is ("
输出：/ssd/yanjc/awlt_results/mmaup_kv/<id>.pt = {
    "kv": {layer: (k, v)}  # legacy tuple, shape [1, 8, T_s, 128] bf16 CPU, layer 28..35
    "input_ids": [...], "vision_starts": [...], "audio_embed_lengths": [...],
    "T_s": int, "p_direct": [...], "gold": int, "n_choices": int,
}
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import wave
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))

from adapters import Salmonn2Adapter  # noqa: E402
from mmaup_data import load_mmaup  # noqa: E402

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
CUE = "The correct answer is ("


def instr_for(s):
    opts = "\n".join(f"({LETTERS[i]}) {c}" for i, c in enumerate(s["choices"]))
    return f"Question: {s['question']}\nOptions:\n{opts}\n" + CUE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--salmonn", default="/ssd/yanjc/models/SALMONN-2-8B")
    ap.add_argument("--out-dir", default="/ssd/yanjc/awlt_results/mmaup_kv")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-dur", type=float, default=180.0,
                    help="跳过总时长超过该秒数的题（SALMONN Zipformer 长音频显存爆炸）")
    args = ap.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    samples = load_mmaup(limit=args.limit)
    def _dur(s):
        t = 0.0
        for p in s["audio"]:
            with wave.open(p) as w:
                t += w.getnframes() / w.getframerate()
        return t
    durs = {s["id"]: _dur(s) for s in samples}
    samples = [s for s in samples if durs[s["id"]] <= args.max_dur]
    print(f"[data] {len(samples)} 题 (<= {args.max_dur}s)", flush=True)

    ad = Salmonn2Adapter(args.salmonn, device=args.device, dtype="bfloat16")
    ad.load()
    proc, smodel = ad.processor, ad.model
    tok = proc.tokenizer
    lab_all = [tok.encode(c, add_special_tokens=False)[0] for c in LETTERS[:12]]
    rows = {}
    meta_path = out_dir / "rows.json"
    if meta_path.exists():
        rows = json.loads(meta_path.read_text())
    t0 = time.time()
    for i, s in enumerate(samples, 1):
        fp = out_dir / f"{s['id']}.pt"
        if fp.exists() and s["id"] in rows:
            continue
        instr = instr_for(s)
        audios = []
        for path in s["audio"]:
            wav, sr = ad._load_wav(path)
            audios.append({"array": wav, "sampling_rate": sr})
        inp = proc(audios=audios, instruction=instr)
        inp = {k: v.to(args.device) for k, v in inp.items() if hasattr(v, "to")}
        input_ids = inp["input_ids"][0].tolist()
        try:
            with torch.inference_mode():
                out = smodel(input_ids=inp["input_ids"], attention_mask=inp["attention_mask"],
                             audio_features=inp["audio_features"],
                             audio_lengths=inp["audio_lengths"],
                             audio_counts=inp["audio_counts"], use_cache=True)
                _, audio_embed_lengths = smodel.encode_audio(inp["audio_features"],
                                                              inp["audio_lengths"])
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            rows[s["id"]] = {"skipped": "oom", "dur": durs[s["id"]]}
            print(f"[oom-skip] {s['id']} dur={durs[s['id']]:.0f}s", flush=True)
            continue
        legacy = out.past_key_values.to_legacy_cache()
        T_s = int(legacy[0][0].shape[2])
        kv = {l: (legacy[l][0].cpu(), legacy[l][1].cpu()) for l in range(28, 36)}
        starts = [j for j, t in enumerate(input_ids) if t == 151652]
        ael = [int(x) for x in audio_embed_lengths.cpu().tolist()]
        n = len(s["choices"])
        p = torch.softmax(out.logits[0, -1, lab_all[:n]].float(), 0).tolist()
        torch.save({"kv": kv, "input_ids": input_ids, "vision_starts": starts,
                    "audio_embed_lengths": ael, "T_s": T_s,
                    "p_direct": p, "gold": s["gold"], "n_choices": n}, fp)
        rows[s["id"]] = {"T_s": T_s, "aligned_len": len(input_ids),
                         "n_audio": len(audios), "gold": s["gold"], "n_choices": n}
        if i % 50 == 0:
            meta_path.write_text(json.dumps(rows), encoding="utf-8")
            print(f"[kv {i}/{len(samples)}] {time.time()-t0:.0f}s T_s={T_s} "
                  f"audio_len={ael}", flush=True)
    meta_path.write_text(json.dumps(rows), encoding="utf-8")
    print("[done]", flush=True)


if __name__ == "__main__":
    main()
