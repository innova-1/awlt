"""MMAR 数据加载与校验。

数据来源：
  meta : /ssd/yanjc/Data/audio/mmar/meta/MMAR-meta.json   （HF: BoJack/MMAR）
  audio: /ssd/yanjc/Data/audio/mmar/extract/audio/*.wav   （mmar-audio.tar.gz 解包）

meta 里 audio_path 写作 "./audio/xxx.wav"，这里统一解析成绝对路径，
下游只从 MmarSample.audio 取文件，不再自己拼路径。

注意：1000 题里有 6 条 answer 与 choices 的字符串不完全相等（换行/尾空格/截断），
这是官方数据本身的瑕疵。官方 scorer 走 token 级匹配，不受影响，
因此这里**不做修正**，保持与官方一致。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class MmarSample:
    id: str
    audio: str                      # 绝对路径
    question: str
    choices: list[str]
    answer: str
    modality: str
    category: str
    sub_category: str | None
    language: str | None
    raw: dict[str, Any] = field(repr=False, default_factory=dict)

    @property
    def n_choices(self) -> int:
        return len(self.choices)


def load_mmar(
    meta_json: str | Path,
    audio_root: str | Path,
    *,
    limit: int | None = None,
    skip_missing: bool = False,
    ids: list[str] | None = None,
) -> list[MmarSample]:
    """读取 MMAR meta 并解析音频绝对路径。

    limit 只用于冒烟（按 meta 原始顺序截断，不加随机性）。
    skip_missing=False 时缺音频直接报错并列出前几条，避免静默少测。
    """
    meta = json.loads(Path(meta_json).read_text(encoding="utf-8"))
    root = Path(audio_root)
    keep_ids = set(ids) if ids else None

    out: list[MmarSample] = []
    missing: list[str] = []
    for rec in meta:
        if keep_ids is not None and rec["id"] not in keep_ids:
            continue
        apath = root / rec["audio_path"].replace("./", "", 1)
        if not apath.is_file():
            missing.append(str(apath))
            if skip_missing:
                continue
        out.append(
            MmarSample(
                id=rec["id"],
                audio=str(apath),
                question=rec["question"],
                choices=list(rec["choices"]),
                answer=rec["answer"],
                modality=rec.get("modality", ""),
                category=rec.get("category", ""),
                sub_category=rec.get("sub-category"),
                language=rec.get("language"),
                raw=rec,
            )
        )
        if limit is not None and len(out) >= limit:
            break

    if missing and not skip_missing:
        raise FileNotFoundError(
            f"{len(missing)} 条音频缺失，例如：\n  " + "\n  ".join(missing[:5])
        )
    return out


def coverage(samples: list[MmarSample]) -> dict[str, dict[str, int]]:
    """按 modality / category / 选项数统计分布，用来确认取子集没有偏。"""
    def tally(key_fn):
        d: dict[str, int] = {}
        for s in samples:
            k = str(key_fn(s))
            d[k] = d.get(k, 0) + 1
        return dict(sorted(d.items()))

    return {
        "modality": tally(lambda s: s.modality),
        "category": tally(lambda s: s.category),
        "n_choices": tally(lambda s: s.n_choices),
    }
