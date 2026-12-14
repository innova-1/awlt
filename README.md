# awlt

音频基线上的 MMAR 评测。目标是先把 **SALMONN-2 在 MMAR 上的官方分数复现出来**，
再谈训练/机制改造——与视觉侧的 [jev-latent-loop](../jev-latent-loop) 同一套方法论：
先复现，再动模型。

- 基准：MMAR（1,000 题音频推理，4 选 1 占 81.5%）
- 底座：SALMONN-2-8B（SPEAR 音频编码器 + Qwen3-8B，模型卡自报 MMAR 64.5）
- 对照：video-SALMONN-2 Pro 8B（Qwen3-VL 主干 + Whisper + Q-Former）

## 结果

| 模型 | 准确率（1000 题） | 官方 | 差 |
|---|---|---|---|
| SALMONN-2-8B | **62.60%** | 64.5 | **−1.9pp** |

与官方脚本逐位一致（`Total Accuracy: 62.60% over 1000 samples`）。
音乐是最弱项（48.5%，206 条），speech 系列稳定在 62–72%。
细节与判读见 [`docs/results.md`](docs/results.md)。

## 目录

```
eval/mmar_data.py     数据加载与校验（meta ↔ wav 一一对应）
eval/prompts.py       题面 preset（MMAR 官方只定计分，题面自选）
eval/adapters.py      模型适配层（新增模型只加一个子类）
eval/normalize.py     字母 -> 选项原文的确定性展开（不改变模型的选择）
eval/gen_mmar.py      生成入口，产出官方脚本可直接读的 predictions.json
eval/score_mmar.py    打分（复用官方 string_match，并交叉核对官方脚本）
docs/                 环境、协议、结果、进度
requirements.txt      推理侧依赖（版本取自实测环境）
third_party/          官方代码（video-SALMONN-2、MMAR；不入库）
```

文档入口：

| 文档 | 内容 |
|---|---|
| [`docs/environment.md`](docs/environment.md) | **环境**：硬件、版本约束、安装、自检、已知坑 |
| [`docs/mmar-eval.md`](docs/mmar-eval.md) | 评测协议：数据、计分、题面、归一化 |
| [`docs/results.md`](docs/results.md) | 结果与判读 |
| [`docs/progress.md`](docs/progress.md) | 进度：已完成 / 下一步 |

## 数据与权重位置

| 项 | 路径 |
|---|---|
| MMAR meta | `/ssd/yanjc/Data/audio/mmar/meta/MMAR-meta.json` |
| MMAR 音频 | `/ssd/yanjc/Data/audio/mmar/extract/audio/*.wav`（1,000 个） |
| 官方计分脚本 | `/ssd/yanjc/Data/audio/mmar/meta/evaluation.py` |
| SALMONN-2-8B | `/ssd/yanjc/models/SALMONN-2-8B` |

## 用法

```bash
PY=/ssd/yanjc/anaconda3/envs/awlt/bin/python

# 冒烟：20 条，确认题面与解析跑通
CUDA_VISIBLE_DEVICES=4 $PY eval/gen_mmar.py \
  --model-path /ssd/yanjc/models/SALMONN-2-8B --out /ssd/yanjc/results/mmar/smoke --limit 20

# 全量
CUDA_VISIBLE_DEVICES=4 $PY eval/gen_mmar.py \
  --model-path /ssd/yanjc/models/SALMONN-2-8B --out /ssd/yanjc/results/mmar/salmonn2-8b

# 打分（自带官方脚本交叉核对）
$PY eval/score_mmar.py --pred /ssd/yanjc/results/mmar/salmonn2-8b/predictions.json
```

## 两条硬约束

1. **题面必须问出选项文本**。官方 scorer 要求答案 token 出现在预测里，
   只回字母的预测 cond1 必然失败，记 0——那测的是格式不是能力。
2. **音频占位符由适配器负责**。SALMONN-2 的 processor 会把 `<audio>` 换成内部标记，
   所以题面里不能出现 `<audio>`。

见 [`docs/mmar-eval.md`](docs/mmar-eval.md)。
