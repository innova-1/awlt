"""General Decision Models（arXiv 2610.03935）Appendix F.1 的读出模板。

State: {state}
Question: {instruction}
Options: (A) {option_1}
...
The correct answer is (

音频作为 state，用 Qwen3-Omni 的音频占位符。
"""
from __future__ import annotations

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
AUDIO_PLACEHOLDER = "<|audio_start|><|audio_pad|><|audio_end|>"
ANSWER_PREFIX = "The correct answer is ("


def labels_for(choices) -> str:
    return LETTERS[: len(choices)]


def paper_body(question: str, choices: list[str], audio: bool = True) -> str:
    state = AUDIO_PLACEHOLDER if audio else ""
    opts = "\n".join(f"({LETTERS[i]}) {c}" for i, c in enumerate(choices))
    return f"State: {state}\nQuestion: {question}\nOptions:\n{opts}\n"


def paper_readout_prompt(question: str, choices: list[str], audio: bool = True) -> str:
    return paper_body(question, choices, audio=audio) + ANSWER_PREFIX


def chat_prefix(body: str) -> str:
    return f"<|im_start|>user\n{body}<|im_end|>\n<|im_start|>assistant\n"


def chain_end_prompt(question: str, choices: list[str], reasoning: str,
                     natural: bool = False) -> str:
    body = paper_body(question, choices)
    suffix = "\n\n(" if natural else "\n" + ANSWER_PREFIX
    return chat_prefix(body) + (reasoning or "") + suffix
