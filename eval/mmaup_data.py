"""MMAU-Pro 数据集加载：test.parquet -> 过滤后的多选题列表（音频已解压到 data/）。"""
from __future__ import annotations

import json
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path("/ssd/yanjc/Data/audio/mmaup")
PARQUET = ROOT / "test.parquet"
MANIFEST = ROOT / "manifest.jsonl"


def load_mmaup(limit: int | None = None, valid_only: bool = True, path: Path | str = PARQUET):
    """返回 [{id, audio(list[str]), question, choices, answer, gold, category, ...}]。

    valid_only: 只保留 choices 非空、>=2 个选项且 answer 在 choices 中的题。
    """
    rows = pq.ParquetFile(str(path)).read().to_pylist()
    out = []
    for r in rows:
        choices = r.get("choices") or []
        ans = r.get("answer")
        if valid_only and (len(choices) < 2 or ans is None or ans not in choices):
            continue
        audio = []
        for a in (r.get("audio_path") or []):
            pa = ROOT / a
            conv = ROOT / "wav16" / (pa.stem + ".wav")
            if conv.exists():
                pa = conv
            audio.append(str(pa))
        out.append({
            "id": r["id"], "audio": audio, "question": r["question"],
            "choices": list(choices), "answer": ans,
            "gold": choices.index(ans) if ans in choices else -1,
            "category": r.get("category"),
            "length_type": r.get("length_type"),
        })
        if limit and len(out) >= limit:
            break
    return out


def write_manifest():
    rows = load_mmaup(valid_only=True)
    with MANIFEST.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[manifest] {len(rows)} -> {MANIFEST}")


if __name__ == "__main__":
    write_manifest()
