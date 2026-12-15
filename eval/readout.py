"""首 token 决策读出（First-Token Decision Readout）。

对应论文 Eq. (11)：把题面渲染成"问题 + 带字母的选项 + 答案前缀"，
取**最后一个前缀位置**的 next-token 分布，只在有效选项的标签 token 上重新归一化。
不生成、不训练，一次前向出决策。

与论文的差异（音频侧适配，必须在文档里注明）：
  · MMAR 没有 "State" 字段，题面省去该行；
  · 论文用纯文本、不加 chat template；SALMONN-2 的 processor 必定套 Qwen3 模板，
    因此答案前缀落在 assistant 轮的开头，语义等价但 token 布局不同；
  · 标签形态实测四种写法差异在 1pp 内（见 docs/sii-rrsd.md），默认用裸字母。
"""

from __future__ import annotations

import string

LETTERS = string.ascii_uppercase


def build_readout_prompt(
    question: str,
    choices: list[str],
    tail: str = "The correct answer is (",
) -> str:
    """渲染读出题面。选项按 (A)(B)… 编号，最后接答案前缀。"""
    if not choices:
        raise ValueError("choices 不能为空")
    if len(choices) > len(LETTERS):
        raise ValueError(f"选项数 {len(choices)} 超过可用标签数 {len(LETTERS)}")
    opts = "\n".join(f"({LETTERS[i]}) {c}" for i, c in enumerate(choices))
    return f"Question: {question}\nOptions:\n{opts}\n{tail}"


def resolve_label_ids(tokenizer, n_options: int, paren: bool = False) -> list[int]:
    """返回前 n_options 个选项标签的单 token id。

    默认用裸字母（"A".."Z"）；paren=True 时用 "(A".."(Z"。
    两者在 Qwen 分词器里都是单 token，实测准确率差异 <1pp。
    若某个标签不是单 token，抛错而不是静默降级——静默降级会让读出悄悄错位。
    """
    ids: list[int] = []
    for ch in LETTERS[:n_options]:
        form = f"({ch}" if paren else ch
        toks = tokenizer.encode(form, add_special_tokens=False)
        if len(toks) != 1:
            raise ValueError(f"标签 {form!r} 不是单 token：{toks}")
        ids.append(toks[0])
    return ids


def readout_probs(logit_row, label_ids: list[int]) -> list[float]:
    """在有效选项标签上做 softmax，返回每个选项的概率。

    logit_row：长度 = 词表大小的 1-D 张量（最后一个前缀位置）。
    只对传入的 label_ids 归一化，与论文 Eq. (11) 一致。
    """
    import torch

    sub = logit_row[label_ids].float()
    return torch.softmax(sub, dim=-1).tolist()


def last_position_index(attention_mask) -> int:
    """右侧 padding 下，最后有效位置的索引。

    SALMONN 的 forward 用右 padding（见 modeling_salmonn.py 的 pad_sequence），
    batch>1 时不能直接用 -1。注意：这里的 attention_mask 是**扩增前**的 mask，
    与 forward 内部扩增后的长度不同，因此只适用于 batch=1；
    batch>1 时请改用 forward 返回的 logits 配合扩增后的 mask。
    """
    return int(attention_mask.sum().item()) - 1
