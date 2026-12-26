# awlt

音频基线上的判别式决策研究：先复现 **SALMONN-2 在 MMAR 上的官方分数**，再验证
"读出 + 蒸馏"能否在不生成自由文本的前提下达到同等甚至更好的决策质量。
与视觉侧的 [jev-latent-loop](../jev-latent-loop) 同一套方法论：先复现，再动模型。

- 基准：MMAR（1,000 题音频推理，4 选 1 占 81.5%）；MMSU（5,000 条，域外测试）
- 底座：SALMONN-2-8B（SPEAR 音频编码器 + Qwen3-8B，模型卡自报 MMAR 64.5）

## 最新实验（2026-12-26）

[分组结果与评测口径](docs/results.md) · [实验进度和下一步](docs/progress.md)

**位置边缘化与跨数据集重排**　冻结 SALMONN-2-8B，在 MMAR 上拟合重排参数后直接迁移到 MMSU 四选一子集。4,547 题上，原顺序准确率为 67.39%，共享前缀的四种轮换取均值达到 69.30%，再用 12 个参数重排达到 **69.89%**，净多答对 114 题。轮换的单题平均延迟从 131.98 ms 增至 142.84 ms，未计重排。分层温度校准将轮换均值的 ECE 从 8.48% 降至 3.89%，准确率保持 69.30%。

[迁移报告、计时与统计区间](docs/jev/rotation-1226/README.md) · [43 个子任务结果](docs/jev/rotation-1226/mmsu_by_task.csv)

### 12 月 23 日的回读和跨模型实验

在 MMSU 全部 5,000 题上，文本回读比直接答案监督净多答对 45 题（69.42% 对 68.52%）。C2C 决策微调在 MMAU-Pro 内部测试达到 64.39%，尚待跨基准验证。已测的 Epoch 3 在 MMAR、MMSU 上均低于各自的 SALMONN 基线。

## 早期基线

**MMAR（官方 string_match 口径）**

| 读法 | 准确率 | n | 中位延迟 |
|---|---:|---:|---:|
| 生成式（基线） | 62.60% | 1000 | 230 ms |
| 首 token 读出（题面对齐） | 62.80% | 1000 | 161 ms |
| 位置边缘化 | **65.49%** | 994 | ~700 ms |
| 锚点蒸馏（留出集） | 61.76% ± 0.94 | 163 | 162 ms |

- 读出与生成式在统计上不可区分（p=0.868），延迟约为 1/1.4。
- 位置边缘化把准确率提高 2.81pp（p=0.011），ECE 从 12.84% 降到 6.97%，代价是 4.3 次前向。
- 锚点蒸馏在留出集上的增益**不显著**（三种子均值 61.76% vs 基线 60.12%，p=0.386）。

**MMSU（域外，4547 道四选一）**

| 读法 | 准确率 | 中位延迟 |
|---|---:|---:|
| 生成式（字母口径） | 64.46% | 361 ms |
| 锚点蒸馏 | **68.64%** | 129 ms |
| 论文报告 | 69.5% | — |

生成式的严格口径（必须输出选项原文）只有 36.35%：模型有 43% 的题只回一个裸字母，
官方 scorer 会判错。字母口径才是可比的数。

**校准**：锚点蒸馏的 ECE 为 4.17%（MMSU）/ 5.99%（MMAR 留出），基线为 15.30% / 14.61%。
但基线只需一个温度参数（T=1.74）即可把 ECE 从 14.61% 压到 7.99%——**校准的大部分改善
来自蒸馏目标里的温度标定，而不是特殊 token**。

细节与判读见 [`docs/sii-rrsd.md`](docs/sii-rrsd.md) §2.7–2.8。

## 蒸馏的做法

```
teacher（离线）  同一道题按全部选项顺序各读一次，按内容平均 → 位置边缘化分布 p_T
                 在训练集上拟合温度 τ，使 softmax(log p_T / τ) 对金标的 NLL 最小
student（一次前向）  题面末尾接可训练的 <|answer|>，读 A–D 的 logits
                 损失 = KL(标定后的 p_T ‖ p_s)
```

| 项 | 值 |
|---|---|
| 可训练 | 锚点嵌入行 + 标签增量 + LoRA r=4（`q_proj`），共约 1.18M |
| 主干 | 冻结，梯度检查点 |
| 数据 | MMAR 四选一，按**视频 id** 切分（649 训练 / 163 留出），避免同源片段泄漏 |
| 多卡 | 每 rank 一个进程，gloo all_reduce（本机卡间无 P2P，NCCL 不可用） |

训练与评测脚本在 `train/`，启动器 `train/launch_dp.sh`。

## 目录

```
eval/mmar_data.py         MMAR 加载与校验（meta ↔ wav 一一对应）
eval/prompts.py           题面 preset（MMAR 官方只定计分，题面自选）
eval/adapters.py          模型适配层（新增模型只加一个子类）
eval/readout.py           首 token 读出：题面、标签解析、softmax
eval/gen_mmar_readout.py  MMAR 读出评测入口
eval/gen_mmsu.py          MMSU 生成式评测
eval/eval_anchor.py       锚点 + LoRA 的评测（含延迟统计）
eval/eval_mmsu_baseline.py MMSU 单次读出 / 位置边缘化基线
eval/mmsu_data.py         MMSU 抽取（parquet 内嵌音频 → 16 kHz wav）
eval/analyze_reliability.py 可靠性图（分箱置信度 vs 正确率）
eval/analyze_temperature.py 温度标定与跨数据集迁移
train/anchor_distill.py   锚点 + LoRA 蒸馏训练
train/build_teacher.py    由轮转读出构造 teacher 并拟合温度
train/lora_baseline.py    纯 LoRA + CE 基线（无 token、无蒸馏）
train/launch_dp.sh        多卡数据并行启动器
docs/                     环境、协议、结果、进度
requirements.txt          推理侧依赖（版本取自实测环境）
```

文档入口：

| 文档 | 内容 |
|---|---|
| [`docs/environment.md`](docs/environment.md) | **环境**：硬件、版本约束、安装、自检、已知坑 |
| [`docs/mmar-eval.md`](docs/mmar-eval.md) | 评测协议：数据、计分、题面、归一化 |
| [`docs/sii-rrsd.md`](docs/sii-rrsd.md) | 读出、去偏、位置边缘化、锚点蒸馏的完整实验记录 |
| [`docs/results.md`](docs/results.md) | 结果与判读 |
| [`docs/progress.md`](docs/progress.md) | 进度：已完成 / 下一步 |

## 数据与权重位置

| 项 | 路径 |
|---|---|
| MMAR meta | `/ssd/yanjc/Data/audio/mmar/meta/MMAR-meta.json` |
| MMAR 音频 | `/ssd/yanjc/Data/audio/mmar/extract/audio/*.wav`（1,000 个） |
| 官方计分脚本 | `/ssd/yanjc/Data/audio/mmar/meta/evaluation.py` |
| MMSU | `/ssd/yanjc/Data/audio/mmsu`（manifest.jsonl + wav16/） |
| SALMONN-2-8B | `/ssd/yanjc/models/SALMONN-2-8B` |
| 蒸馏产物 | `/ssd/yanjc/results/anchor/` |

## 用法

```bash
PY=/ssd/yanjc/anaconda3/envs/awlt/bin/python

# 生成式基线
CUDA_VISIBLE_DEVICES=4 $PY eval/gen_mmar.py \
  --model-path /ssd/yanjc/models/SALMONN-2-8B --out /ssd/yanjc/results/mmar/salmonn2-8b
$PY eval/score_mmar.py --pred /ssd/yanjc/results/mmar/salmonn2-8b/predictions.json

# 首 token 读出（与生成式同题面）
CUDA_VISIBLE_DEVICES=4 $PY eval/gen_mmar_readout.py \
  --model-path /ssd/yanjc/models/SALMONN-2-8B --prompt-style generative \
  --out /ssd/yanjc/results/mmar/readout-aligned

# 构造 teacher 并训练锚点蒸馏（单卡）
$PY train/build_teacher.py
CUDA_VISIBLE_DEVICES=4 $PY train/anchor_distill.py \
  --epochs 6 --lora-r 4 --teacher /ssd/yanjc/results/anchor/teacher.json \
  --out /ssd/yanjc/results/anchor/anchor_seed1.pt

# 评测蒸馏学生
CUDA_VISIBLE_DEVICES=4 $PY eval/eval_anchor.py \
  --ckpt /ssd/yanjc/results/anchor/anchor_seed1.pt --data mmsu
```

## 两条硬约束

1. **题面必须问出选项文本**。官方 scorer 要求答案 token 出现在预测里，
   只回字母的预测 cond1 必然失败，记 0——那测的是格式不是能力。
2. **音频占位符由适配器负责**。SALMONN-2 的 processor 会把 `<audio>` 换成内部标记，
   所以题面里不能出现 `<audio>`。

见 [`docs/mmar-eval.md`](docs/mmar-eval.md)。
