"""把模型输出归一化成"含选项文本"的形式，供 MMAR 官方 scorer 使用。

为什么需要这一步：
    MMAR 官方 scorer 是 token 级 string_match——answer 的所有 token 必须
    出现在预测里（cond1），且预测不能含干扰项独有 token（cond2）。
    SALMONN-2 面对"请回答字母和原文"的题面时仍然只回 `B`、`(C)`，
    cond1 必然失败，于是不管答对答错一律记 0。这不是能力问题，是格式问题。

为什么展开不会虚高分数：
    展开只做 `字母 -> 对应选项原文` 的确定性映射，不猜测、不纠错。
    - 字母正确 -> 展开得到答案原文，cond1/cond2 都通过（该得的分）；
    - 字母错误 -> 展开得到的正是某个干扰项原文，其 token 属于
      incorrect_tokens，cond2 判失败（该丢的分照丢）。
    因此展开后的准确率 == 字母准确率，是同一件事的两种表示。

原始输出始终保存在 detail.jsonl 里，predictions.json 里也保留
`model_prediction_raw`，事后可以核对。

不支持的情形（返回 None，调用方应原样保留文本）：
    - 输出里有多于一个选项字母被当作答案（例如 "A or B"）；
    - 输出以字母开头但后面跟了实质内容（例如 "B. Because ..."）
      ——这种保留原文，交给官方 scorer 自己判断。
"""

from __future__ import annotations

import re
import string

LETTERS = string.ascii_uppercase

# 允许的字母形态："B" / "(B)" / "B." / "B)" / "B:" / "**B**" / "B、"
_LETTER_ONLY = re.compile(
    r"^[\s*_\"'`]*\(?([A-Za-z])\)?[\s*_\"'`:：.。,、\-–—]*$"
)


def expand_letter(text: str, choices: list[str]) -> tuple[str, bool]:
    """若 text 只是单个选项字母，返回 (选项原文, True)；否则 (原文本, False)。"""
    raw = (text or "").strip()
    if not raw:
        return raw, False

    m = _LETTER_ONLY.match(raw)
    if not m:
        return raw, False

    idx = LETTERS.index(m.group(1).upper())
    if idx >= len(choices):
        return raw, False
    return str(choices[idx]), True


def parse_letter(text: str, choices: list[str]) -> str | None:
    """取出预测里指代的选项字母；取不到返回 None。

    只用于**诊断**（对比字母准确率与文本准确率），不参与官方计分。
    优先认开头字母（含 "(B)" 形态），其次认括号里的字母。
    """
    raw = (text or "").strip()
    if not raw:
        return None
    m = re.match(r"^[\s*_\"'`]*\(?([A-Za-z])\)?(?=[\s*_\"'`:：.。,、\-–—]|$)", raw)
    if m:
        letter = m.group(1).upper()
        if LETTERS.index(letter) < len(choices):
            return letter
    return None


def normalize(text: str, choices: list[str]) -> tuple[str, dict]:
    """返回 (给官方 scorer 的文本, 归一化元信息)。"""
    expanded, did = expand_letter(text, choices)
    return expanded, {
        "expanded_letter": did,
        "pred_letter": parse_letter(text, choices),
    }
