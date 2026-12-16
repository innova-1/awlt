"""MMSU 音频多选题数据集：parquet（音频内嵌为 bytes）→ 逐条 wav + manifest.jsonl。

数据来自 `ddwang2000/MMSU`，三片 train-*.parquet，每片约 1667 条。
字段：id / task_name / audio{bytes,path} / question / choice_a..d / answer_gt。

**注意**：MMSU 的文件扩展名是 .wav，内容其实是 MP3（以 ID3 开头），scipy 读不了。
因此这里落两份：`wav/` 存原始字节，`wav16/` 用 ffmpeg 转成真正的 16 kHz 单声道 wav。
manifest 里记的是 `wav16/` 的路径。
不做任何题目筛选——筛选留给训练脚本，避免这里偷偷改变口径。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import subprocess

import pyarrow.parquet as pq

DEFAULT_ROOT = "/ssd/yanjc/Data/audio/mmsu"
CHOICE_KEYS = ("choice_a", "choice_b", "choice_c", "choice_d")


def extract(root: Path, shards: list[str] | None = None) -> list[dict]:
    data_dir = root / "data"
    wav_dir = root / "wav"
    wav16_dir = root / "wav16"
    wav_dir.mkdir(parents=True, exist_ok=True)
    wav16_dir.mkdir(parents=True, exist_ok=True)

    paths = sorted(data_dir.glob("train-*.parquet"))
    if shards:
        paths = [p for p in paths if p.stem in shards]

    rows: list[dict] = []
    for path in paths:
        f = pq.ParquetFile(path)
        for batch in f.iter_batches(batch_size=256):
            for r in batch.to_pylist():
                audio = r.get("audio") or {}
                blob = audio.get("bytes")
                name = audio.get("path") or f"{r['id']}.wav"
                if not blob:
                    continue
                out = wav_dir / Path(name).name
                if not out.exists():
                    out.write_bytes(blob)
                conv = wav16_dir / Path(name).with_suffix(".wav").name
                if not conv.exists():
                    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(out),
                                    "-ar", "16000", "-ac", "1", str(conv)], check=True)
                rows.append({
                    "id": r["id"],
                    "task": r.get("task_name"),
                    "audio": str(conv),
                    "question": r["question"],
                    "choices": [r[k] for k in CHOICE_KEYS],
                    "answer": r["answer_gt"],
                })
        print(f"[extract] {path.name} -> 累计 {len(rows)} 条", flush=True)

    manifest = root / "manifest.jsonl"
    with manifest.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[done] {len(rows)} 条 -> {manifest}")
    return rows


def convert_all(root: str | Path = DEFAULT_ROOT) -> int:
    """把 wav/ 下已有的原始文件补转成 wav16/。返回新转换的数量。"""
    root = Path(root)
    src, dst = root / "wav", root / "wav16"
    dst.mkdir(parents=True, exist_ok=True)
    n = 0
    for f in sorted(src.glob("*.wav")):
        out = dst / f.name
        if out.exists():
            continue
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(f),
                        "-ar", "16000", "-ac", "1", str(out)], check=True)
        n += 1
    return n


def load_manifest(root: str | Path = DEFAULT_ROOT) -> list[dict]:
    path = Path(root) / "manifest.jsonl"
    return [json.loads(line) for line in path.open(encoding="utf-8")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--shards", nargs="*", default=None,
                    help="只处理指定的 parquet 名（不含扩展名）")
    ap.add_argument("--convert-only", action="store_true",
                    help="不读 parquet，只把 wav/ 补转成 wav16/")
    args = ap.parse_args()
    if args.convert_only:
        print(f"[convert] {convert_all(Path(args.root))} 个文件")
        return
    extract(Path(args.root), args.shards)


if __name__ == "__main__":
    main()
