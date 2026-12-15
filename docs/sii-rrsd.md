# SII-Decision 的音频侧复现：读出与自我蒸馏

> 目标：把 *General Decision Models*（arXiv 2610.03935）第 6 节的两个步骤搬到
> SALMONN-2-8B + MMAR 上。**判据是"方法成立"，不是冲分。**
> 状态：阶段 0（探针）已完成，结论改变了原计划。

## 1. 论文的两步

**First-Token Decision Readout（Eq. 11）**：题面渲染成
`Question / Options: (A) … / The correct answer is (`，取最后一个前缀位置的
next-token 分布，只在有效选项的标签 token 上归一化。零训练，一次前向。

**Reasoning-to-Readout Self-Distillation（Eq. 12）**：同一模型开 thinking 生成 2 条推理链，
在链末读出 q(y|x,r)，平均成 q̄；学生是不带推理的同一模型，在首个答案 token 上对齐 q̄，
外加 KL 锚定冻结的读出 p0。目标不含金标。

关键前提：**模型必须能"先想再答"**，且想完之后决策更好。论文在 JEval 上观察到
"thinking 修复几乎所有读出错误、几乎不破坏原本正确的答案"。

## 2. 阶段 0 探针（已完成）

脚本：`eval/probes/probe_readout.py`、`eval/probes/probe_reading.py`、`eval/probes/probe_chain.py`

### 2.1 标签 token：两种形态都可用

| 形态 | id | 单 token |
|---|---|---|
| `A` | 32 | 是 |
| `(A` | 4346 | 是 |
| `B` / `(B` | 33 / 5349 | 是 |
| `C` / `(C` | 34 / 3025 | 是 |
| `D` / `(D` | 35 / 5432 | 是 |

### 2.2 单次前向能拿到 logits

`SalmonnForConditionalGeneration.forward` 直接返回 base_llm 的 `CausalLMOutput`，
`out.logits` 形状 `(1, L, 151936)`，L 已包含音频帧与时间戳的扩展位置。
batch=1 时取 `logits[0, -1, :]` 即最后有效位（模型用右 padding，batch>1 需按 mask 索引）。

四种"题面收尾 × 标签形态"组合在 100 条上的准确率：

| 收尾 | 标签 | acc |
|---|---|---|
| `The correct answer is (` | 裸字母 | 67.00% |
| `The correct answer is ` | `(X` | 67.00% |
| `Answer: ` | 裸字母 | 67.00% |
| `Answer: ` | `(X` | 66.00% |

差异 ≤1pp，读出形态不敏感。默认用裸字母。

### 2.3 致命发现：模型不会"先想再答"

- `enable_thinking=True` **不产生任何思考块**。三种设置（原始题面 / 显式要求推理 /
  thinking=True + 显式要求）下，模型都是**先写出答案，再补一段解释**。
- 题面要求"先描述证据、不要作答"时，它确实会描述（平均 67 词），
  但把这段描述接回答案前缀再做链末读出，准确率从 **72% 掉到 56%**：

| 指标 | 值（50 条） |
|---|---|
| 直接读出 | 72.00% |
| 链末读出（描述后） | 56.00% |
| 决策被改变 | 13/50 |
| 修复 / 破坏 | **1 / 9** |

论文的方向是"几乎只修不坏"，这里是"几乎只坏不修"。**RRSD 的前提在 SALMONN-2 上不成立。**

### 2.4 全量 1000 题：读出与生成式打平（略低）

`eval/gen_mmar_readout.py` → `/ssd/yanjc/results/mmar/readout-zero`，官方 scorer 判定。

| 读数 | 准确率 |
|---|---|
| 生成式（`letter_text`，已有基线） | **62.60%（626/1000）** |
| 首 token 读出（零样本） | **60.20%（602/1000）** |

配对分析（同样的 1000 题，官方 `string_match`）：

| 情形 | 题数 |
|---|---|
| 两者都对 | 542 |
| 只有生成式对 | 84 |
| 只有读出对 | 60 |
| 两者都错 | 314 |

McNemar χ²=3.67，**p=0.055**——差异不显著，但方向是读出略弱，不是"略强"。

**探针里的乐观数字是子集偏差**，必须记下来避免后人重犯：

| 子集 | 生成式 | 读出 |
|---|---|---|
| 前 50 条 | 72.0% | 72.0% |
| 前 100 条 | 67.0% | 67.0% |
| 后 900 条 | 62.1% | 59.4% |

前 100 条本身比全量容易 4.4pp，两条线在容易的子集上完全重合，
所以"探针 67%"与"全量 60.2%"并不矛盾，是同一个模型在难易不同的题上的表现。

校准：读出平均置信度 **0.727**，实际准确率 **0.602**，Brier **0.2077** ——明显过度自信。

## 3. 结论

计划里两条判据 **都没有达到**，按约定停在这里，不进训练。

| 判据 | 结果 | 结论 |
|---|---|---|
| 零样本读出 ≥ 生成式 | 60.20% vs 62.60%，p=0.055 | 未达到（打平略低） |
| thinking/链末读出显著优于直接读出 | 56% vs 72%（50 条），修复/破坏 = 1/9 | 未达到（方向相反） |

具体原因：

1. **模型没有原生 thinking**。`enable_thinking=True` 不产生思考块，一律"先答后解释"。
2. **伪造的教师链会损害决策**。让它先描述证据再接回答案前缀，准确率从 72% 掉到 56%；
   修复 1 条、破坏 9 条，与论文"几乎只修不坏"的方向相反。蒸馏它等于把学生往更差拉。
3. 这与论文自己的限制一致：蒸馏能搬运"权衡证据"，搬不动真正的中间计算。
   音频题里直接读出比它的解释更准，说明**解释不是决策过程的一部分，而是事后合理化**。
4. 读出本身也没有取代生成式。它在不需要解码、单题 0.18 s 上是有价值的，
   但准确率打平略低，且明显过度自信（置信度 0.727 vs 准确率 0.602）。

**结论：SII-Decision 的两步在 SALMONN-2-8B + MMAR 上不成立。** 这是一个负面结果，
不是实现问题——探针、阈值、口径都已单独验证过。

### 仍然有价值的三件事

1. **读出与生成式互补**：60 题只有读出对、84 题只有生成式对。两者的错误集合不同，
   可以作为后续"按置信度路由"的素材，但读出过度自信，需要先校准。
2. **读出速度快两个数量级**（0.18 s vs 0.55–2 s），在延迟敏感的场合仍有意义。
3. **负结果本身可写**：论文的结论建立在文本决策任务上，音频侧的可迁移性此前没有证据。
   本项目的三条探针（无 thinking、链末退化、读出打平）是可复现的对照。

## 4. 复现命令

```bash
PY=/ssd/yanjc/anaconda3/envs/awlt/bin/python

# 阶段 0 探针
CUDA_VISIBLE_DEVICES=3 $PY eval/probes/probe_readout.py --n 5
CUDA_VISIBLE_DEVICES=3 $PY eval/probes/probe_reading.py --limit 100
CUDA_VISIBLE_DEVICES=3 $PY eval/probes/probe_chain.py --limit 50

# 阶段 1 全量读出
CUDA_VISIBLE_DEVICES=3 $PY eval/gen_mmar_readout.py \
  --model-path /ssd/yanjc/models/SALMONN-2-8B \
  --out /ssd/yanjc/results/mmar/readout-zero

$PY eval/score_mmar.py --pred /ssd/yanjc/results/mmar/readout-zero/predictions.json
```
