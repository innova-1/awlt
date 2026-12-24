# SALMONN-2 与 R2 的基线核对

## 论文报告

[SALMONN-2 论文第 7 页表 VI](https://arxiv.org/pdf/2607.17079#page=7) 将较小版本列作 9B，[作者发布的 SALMONN-2-8B 模型卡](https://huggingface.co/marcoyang/SALMONN-2-8B) 说明语言骨干为 Qwen3-8B，列出的三项成绩一致。准确率单位为 %。

| 模型 | MMAU-Pro | MMAR | MMSU |
|---|---:|---:|---:|
| MOSS-Audio | 57.5 | 64.4 | 66.4 |
| SALMONN-2，Qwen3-8B | 58.5 | 64.5 | 69.5 |
| SALMONN-2，30B-A3B | 60.3 | 67.6 | 72.0 |

[官方仓库](https://github.com/marcoyang1998/salmonn-2#inference) 说明批量推理只生成回答。未找到复现表 VI 三项分数的完整题面、解码和计分配置。MMSU 69.5% 作为论文参考，不能从 69.60% 与 69.5% 的差值推断模型提升。

## MMSU 逐题复核

核对共享盘的 5000 个唯一题号和金标。差值为种子 500 的 R2 四步减去各行。近似 95% 区间按 4768 个音频 PCM 哈希聚类，考虑题目配对，未涵盖训练种子差异和反复选模的不确定性。

| 对照 | 答对题数 | 准确率 | R2 净增题数 | 差值及区间，百分点 |
|---|---:|---:|---:|---:|
| SALMONN-2，MMSU 字母生成题面，未解析计错 | 3424 | 68.48% | +56 | +1.12 [0.18, 2.06] |
| SALMONN-2，R2 同提示首位置读出 | 3348 | 66.96% | +132 | +2.64 [1.82, 3.46] |
| 仅答案监督 LoRA | 3426 | 68.52% | +54 | +1.08 [0.42, 1.74] |
| 同一 R2 权重，一步 | 3436 | 68.72% | +44 | +0.88 [0.34, 1.42] |
| P4 并行四次计算 | 3475 | 69.50% | +5 | +0.10 [−0.27, 0.47] |
| 单步 MLP，与 R2 新增参数量相同 | 3484 | 69.68% | −4 | −0.08 [−0.51, 0.35] |
| R2 四步 | 3480 | 69.60% | — | — |

按 [MMSU 题面](https://github.com/dingdongwang/MMSU/blob/main/mmsu_inference.py) 与 [评分脚本](https://github.com/dingdongwang/MMSU/blob/main/mmsu_evaluation.py) 复核已有回答。3 条无法解析的文本被跳过后为 3424/4997，即 68.52%。它与答案监督 LoRA 的 3426/5000 四舍五入后相同，分母和方法不同。

按全部题计分，R2 相对字母生成多答对的 56 题中，32 题来自 453 道二选一，24 题来自 4547 道四选一。后者提升 0.53 个百分点，区间 [−0.40, 1.45]。生成基线提示含四个字母，R2 限制在有效选项，二选一差异可能包含候选限制效应。原模型在同分步提示下首位置分配给有效候选的总概率中位数只有 36.90%，因此直接截取候选也不能代表它所有生成能力。

## 使用建议

R2 用过 MMAR 的 676 道训练题，整套 MMAR 不能用于声称独立泛化。[MMAU-Pro 结果](results/pro.md) 只覆盖 1184 道短音频四选一题，须补原模型在相同题号、相同提示与读出下的结果。MMSU 主表同时列论文值、原模型生成与直接读出、答案监督和等参数 MLP。以多种子配对结果判断循环贡献。

### 共享盘记录

- 字母生成保存在 `/ssd/yanjc/results/anchor/mmsu_official_gen.json`。
- 在 `/ssd/yanjc/codex/` 下，首位置基线来自 `mmsu-stage4/results/base.jsonl`，答案监督来自 `coconut-stage5/results/answer1.jsonl`，单步 MLP 来自 `adaptive-review/results/mlp.jsonl`。
- 并行对照与 R2 依次为 `latent-loop/results/p4.jsonl` 和 `latent-loop/r2-next/results/long.jsonl`。音频分组来自 `review-check/pairs.json`。
