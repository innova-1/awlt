"""MMAR 题面构造。

MMAR 官方只规定了**计分方式**（`code/evaluation.py`，token 级 string_match），
没有规定题面。因此题面是本项目自选的，必须满足两条：

1. **必须引出选项文本，不能只回字母**。
   官方 scorer 要求 answer 的所有 token 出现在预测里（cond1）；
   预测成 "B" 时 cond1 必然失败，直接记 0，与模型能力无关。
2. 同一批对比的所有模型必须用同一套题面，否则数字不可比。

音频占位符在这里不拼——它属于模型适配层（不同模型用 <audio> / <|audio|> 等），
见 eval/adapters.py。
"""

from __future__ import annotations

import string
from dataclasses import dataclass

LETTERS = string.ascii_uppercase

# 与 eval/readout.py 保持同一套字母表，避免两条线用不同标签
ALPHABETS: dict[str, str] = {
    "abcd": string.ascii_uppercase,
    "xyz": "XYZWIJKLMNOPQRSTUVABCDEFGH",
    # 打乱版：把 Y 从第 2 槽挪到第 3 槽、X 从第 1 槽挪到第 2 槽，
    # 用来分开"字母 token 先验"与"槽位偏好"——两者在顺序字母表里是绑死的。
    "xyz_swap": "XWYZIJKLMNOPQRSTUVABCDEFGH",
    "qrst": "QRSTUVWXYZABCDEFGHIJKLMNOP",
    "digit": "1234567890",                 # 数字单 token（1->16, 2->17, ...）
    "lower": "abcdefghij",                 # 小写单 token（a->64, b->65, ...）
}


@dataclass(frozen=True)
class PromptSpec:
    """一个题面模板。body 由 question + 选项块拼成，问题在选项之上。"""

    name: str
    option_format: str      # "({letter}) {text}" | "{letter}. {text}" | "{letter}) {text}"
    instruction: str        # 放在选项之后
    options_first: bool = False

    def render(self, question: str, choices: list[str], alphabet: str | None = None) -> str:
        letters = ALPHABETS.get(alphabet or "abcd", LETTERS)
        opts = "\n".join(
            self.option_format.format(letter=letters[i], text=c)
            for i, c in enumerate(choices)
        )
        parts = [opts, "Question: " + question] if self.options_first else [question, opts]
        body = "\n".join(parts)
        return f"{body}\n\n{self.instruction}" if self.instruction else body


PRESETS: dict[str, PromptSpec] = {
    # 默认口径：要字母 + 原文。字母让模型有明确的定位锚，原文保证 scorer 能匹配。
    "letter_text": PromptSpec(
        name="letter_text",
        option_format="({letter}) {text}",
        instruction="Answer with the option's letter and its full text.",
    ),
    # 只要原文，用于检验"要求字母"是否干扰输出格式。
    "text_only": PromptSpec(
        name="text_only",
        option_format="({letter}) {text}",
        instruction="Answer with the correct option's full text only.",
    ),
    # 无指令，最接近"不调教"的对照。
    "bare": PromptSpec(
        name="bare",
        option_format="({letter}) {text}",
        instruction="",
    ),
    # 选项在前、问题在后，检验顺序敏感度。
    "options_first": PromptSpec(
        name="options_first",
        option_format="({letter}) {text}",
        instruction="Answer with the option's letter and its full text.",
        options_first=True,
    ),
}

DEFAULT_PRESET = "letter_text"


def get_preset(name: str) -> PromptSpec:
    if name not in PRESETS:
        raise KeyError(f"未知题面 preset: {name}；可选 {sorted(PRESETS)}")
    return PRESETS[name]


def build_prompt(
    question: str,
    choices: list[str],
    preset: str = DEFAULT_PRESET,
    alphabet: str | None = None,
) -> str:
    return get_preset(preset).render(question, choices, alphabet=alphabet)
