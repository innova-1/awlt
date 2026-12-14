"""SALMONN-2 网页 demo：上传/选择一段音频，提问，看模型回答。

不引入 gradio，直接用已装的 fastapi + 单文件 HTML，避免与 torch/transformers 版本冲突。
模型常驻显存，单进程串行推理（一把锁），足够一个人体验用。

启动：
  CUDA_VISIBLE_DEVICES=1 python demo/server.py --port 7860
然后浏览器打开 http://<本机IP>:7860

两个入口：
  1. 「MMAR 体验」：从 1000 道题里抽一题，自动带上音频、题干和四个选项，可看答案；
  2. 「自由提问」：上传自己的音频（wav/mp3/flac），写任意指令。
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import threading
import time
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))

from adapters import build_adapter  # noqa: E402
from prompts import PRESETS, build_prompt  # noqa: E402

META = Path("/ssd/yanjc/Data/audio/mmar/meta/MMAR-meta.json")
AUDIO_ROOT = Path("/ssd/yanjc/Data/audio/mmar/extract")
UPLOAD_DIR = Path("/ssd/yanjc/tmp/demo_audio")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="SALMONN-2 demo")

STATE: dict = {"adapter": None, "samples": [], "lock": threading.Lock()}


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (Path(__file__).parent / "index.html").read_text(encoding="utf-8")


@app.get("/api/samples")
def samples(n: int = 8, seed: int | None = None):
    """随机抽 n 道 MMAR 题（含音频 URL、题干、选项）。"""
    rng = random.Random(seed)
    pool = rng.sample(STATE["samples"], min(n, len(STATE["samples"])))
    out = []
    for s in pool:
        out.append({
            "id": s["id"],
            "audio_url": f"/audio/{Path(s['audio_path']).name}",
            "question": s["question"],
            "choices": s["choices"],
            "answer": s["answer"],
            "modality": s.get("modality", ""),
            "category": s.get("category", ""),
        })
    return {"samples": out}


@app.get("/audio/{name}")
def audio(name: str):
    # 只允许 MMAR 目录下的文件名，防止路径穿越
    path = AUDIO_ROOT / "audio" / Path(name).name
    if not path.is_file():
        raise HTTPException(404, "audio not found")
    return FileResponse(path, media_type="audio/wav")


@app.post("/api/ask")
async def ask(
    instruction: str = Form(...),
    max_new_tokens: int = Form(256),
    do_sample: bool = Form(False),
    temperature: float = Form(1.0),
    audio: UploadFile | None = File(None),
    audio_name: str | None = Form(None),
    sample_id: str | None = Form(None),
):
    """音频三种来源：上传文件 / MMAR 文件名 / MMAR 题目 id。

    自由提问用的就是这条：音频可以来自 MMAR，instruction 完全由用户写。
    """
    if audio is not None and audio.filename:
        suffix = Path(audio.filename).suffix or ".wav"
        dst = UPLOAD_DIR / f"upload-{int(time.time()*1000)}{suffix}"
        dst.write_bytes(await audio.read())
        audio_path = str(dst)
    elif sample_id:
        hit = next((s for s in STATE["samples"] if s["id"] == sample_id), None)
        if hit is None:
            raise HTTPException(404, "sample not found")
        audio_path = hit["audio_path"]
    elif audio_name:
        cand = AUDIO_ROOT / "audio" / Path(audio_name).name
        if not cand.is_file():
            raise HTTPException(404, "audio not found")
        audio_path = str(cand)
    else:
        raise HTTPException(400, "需要上传音频或选择一道题")

    adapter = STATE["adapter"]
    if adapter is None:
        raise HTTPException(503, "模型尚未加载完成")

    t0 = time.time()
    # 模型的 processor 是单实例、非线程安全的，串行化
    with STATE["lock"]:
        try:
            text = adapter.generate(
                audio_path,
                instruction,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                temperature=temperature,
                top_p=0.8,
            )
            err = None
        except Exception as exc:
            text, err = "", f"{type(exc).__name__}: {exc}"

    return {
        "text": text,
        "error": err,
        "seconds": round(time.time() - t0, 2),
    }


@app.get("/api/health")
def health():
    return {"model_loaded": STATE["adapter"] is not None}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default="/ssd/yanjc/models/SALMONN-2-8B")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    print("[demo] 载入 MMAR 题库 ...", flush=True)
    raw = json.loads(META.read_text(encoding="utf-8"))
    STATE["samples"] = [
        {**s, "audio_path": str(AUDIO_ROOT / s["audio_path"].replace("./", "", 1))}
        for s in raw
        if (AUDIO_ROOT / s["audio_path"].replace("./", "", 1)).is_file()
    ]
    print(f"[demo] 题库 {len(STATE['samples'])} 条", flush=True)

    print(f"[demo] 加载模型 {args.model_path} ...", flush=True)
    t0 = time.time()
    STATE["adapter"] = build_adapter("salmonn2", args.model_path, args.device, "bfloat16")
    print(f"[demo] 模型就绪，用时 {time.time()-t0:.1f}s", flush=True)

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
