# CLAUDE.md · awlt 项目常驻指令

> 换服务器 / 换 Claude 会话后**先读这一份**。细节见 `README.md` 与 `docs/`。

## 1. 这是什么

毕设 + 论文：**音频侧的判别式决策模型**。在 SALMONN-2-8B（SPEAR 音频编码器 + Qwen3-8B）
上验证"首 token 读出 + 蒸馏"能否替代自由文本生成，并研究置信度 / 校准 / 循环深度。

评测集：**MMAR**（1000 题音频多选，4 选 1 占 81.5%）、**MMSU**（5000 条，域外测试）。
当前主线还有 **MMAU-Pro**（新拿到的第三套，4 选 1 共 4020 条可用）。

## 2. 路径速查

| 项 | 路径 |
|---|---|
| 仓库 | `/home/yanjc/awlt`（本地盘）；共享副本 `/ssd/yanjc/awlt`（可能落后） |
| conda 环境 | `/ssd/yanjc/anaconda3/envs/awlt/bin/python`（torch 2.9.0+cu128，transformers 4.57.6） |
| 模型 | `/ssd/yanjc/models/SALMONN-2-8B`（17.7 GB bf16） |
| MMAR | `/ssd/yanjc/Data/audio/mmar/`（`meta/MMAR-meta.json`，`extract/audio/*.wav`） |
| MMSU | `/ssd/yanjc/Data/audio/mmsu/`（`manifest.jsonl` + `wav16/`） |
| MMAU-Pro | `/ssd/yanjc/Data/audio/mmaup/`（`test.parquet` + `data.zip` 45 GB，C2C 预处理后可用 3,371 题） |
| teacher | `/ssd/yanjc/results/anchor/teacher.json`（τ=1.30，648 行） |
| 蒸馏产物 | `/ssd/yanjc/results/anchor/*.pt` |
| 探针结果 | `/ssd/yanjc/results/probe_loop_v2.json`、`probe_loop.json` |
| wandb 离线 | `/ssd/yanjc/log/awlt/wandb/` |

- `/ssd` 是 NFS（`10.0.0.217:/ssd`），`/home` 是本地盘（只剩 14 G）。
  仓库位于本地盘，`~/awlt_results` 指向 `/hdd/yanjc/awlt_results`。
- 代理：`http_proxy=http://10.0.0.204:1080`（出网唯一出口）。
- HF：`HF_HOME=/ssd/yanjc/hf_cache`；`HF_ENDPOINT=hf-mirror.com` 对部分组织返回 308，
  下载大文件时用 `env -u HF_ENDPOINT` 走直连。

## 3. 早期基线（最新数据见 [结果](docs/results.md)）

**MMAR（官方 string_match 口径）**

| 读法 | 准确率 | n |
|---|---:|---:|
| 生成式（基线） | 62.60% | 1000 |
| 首 token 读出（题面对齐） | 62.80% | 1000 |
| 位置边缘化 | **65.49%** | 994 |
| 锚点蒸馏（留出） | 61.76% ± 0.94 | 163 |

- 读出 ≈ 生成式（p=0.868），中位延迟降低 30%（161 vs 230 ms）。
- 边缘化 +2.81pp（p=0.011），ECE 12.84→6.97，代价 4.3× 前向。
- 锚点蒸馏增益**不显著**（p=0.386）。

**MMSU（域外，4547 条有效项）**

| 读法 | 准确率 |
|---|---:|
| 生成式（字母口径） | 64.46% |
| 锚点蒸馏学生 | **68.64%** |
| 论文报告 | 69.5% |

- 校准：学生 ECE 4.17% / 5.99%；但基线一个温度参数 T=1.74 就能把 ECE 从 14.61% 压到 7.99%。
- 低置信度回退到边缘化**无收益**；纯 LoRA+CE 为 61.35%（置信度 94%，过拟合）。

**looped transformer（阶段 0，零训练探针，`docs/sii-rrsd.md` §2.9）**

循环最后 k 层 R 次，全部严重掉点（n=200，基线 58.5%）：
k=4,R=2 最好也只有 49.0%，其余 26–32%（≈随机 25%）。
**结论：预训练层只学过被调用一次，必须训练（阶段 1）才可能有效。**

## 4. 下一步（2026-12-23）

先看 [最新进展](docs/progress.md)。五折 CV、C2C 单卡复评、Epoch 2/3 迁移和回读首轮均已完成。下一轮优先做 Decision1 迁移与回读多种子对照。

### 早期计划及命令（历史记录，不代表当前队列）

1. **完成 looped transformer 阶段 1 训练**（脚本已写、smoke 通过、正式跑两次都被别人挤爆显存）：
   ```bash
   # 主实验
   train/wait_and_launch.sh 21000 /tmp/loop_k4_r4.log train/loop_distill.py \
     --loop-k 4 --loop-r 4 --lora-r 4 --epochs 6 --seed 0 --split-seed 0 \
     --wandb-mode offline --run-id loop-k4-r4 \
     --out /ssd/yanjc/results/anchor/loop_k4_r4.pt
   # 消融（所有步共享 LoRA，检验"打破对称性"是否必要）
   # 同上 + --share-steps --run-id loop-k4-r4-shared \
   #        --out /ssd/yanjc/results/anchor/loop_k4_r4_shared.pt
   ```
   每组会评测 R=1..4 的准确率/置信/ECE。对比基线：单次读出 60.12%、蒸馏 61.76%。
2. **`--no-anchor` 消融**（从没跑成过，同样被显存挤爆）：
   ```bash
   train/wait_and_launch.sh 21000 /tmp/distill_noanchor.log train/anchor_distill.py \
     --epochs 6 --test-frac 0.2 --lora-r 4 --lr 3e-3 --lora-lr 1e-4 --seed 1 --split-seed 0 \
     --no-anchor --wandb-mode offline --run-id distill-noanchor \
     --out /ssd/yanjc/results/anchor/anchor_noanchor.pt
   ```
3. **MMAR 5 折 CV**——目前留出集只有 163 条，σ≈0.94pp，+1.6pp 的增益测不出来；
   在 pos 1.6pp 需要约 3000 条配对测试。
4. **MMAU-Pro**：`test.parquet` 已就绪（5305 行，4 选 1 可用 4020 条）；
   `data.zip` 还没解压，需要写 `eval/mmaup_data.py` 建 manifest + 零样本读出。
   **注意**：金标位置分布 23.6/23.0/22.6/30.8%（偏 slot 3），必须同时报按金标位置分层的
   平衡准确率；音频最长 10 分钟（10 token/秒 → 最多 ~6000 音频 token）。
5. **Qwen3-Omni 教师探针**（需要 H800，已申请 34 号机）；Qwen3-Omni-30B-A3B-Thinking
   bf16 59 GB / AWQ 4-bit 19 GB，4090 装不下。

## 5. 硬约束 / 工作协议

- **任何数据改动先问用户**（换 split、加数据集、改格式）。
- **只 kill 自己启动的进程**（精确匹配 cmdline），不碰别人的。
- 长任务挂后台并写日志，立刻回话，不要守着轮询。
- 汇报三件事：**主线进度 / 后台在跑什么（日志路径）/ 待决策**。
- **MMSU 不能当训练集**（全量 5,000 题，其中四选一 4,547 题）。
- 训练/测试切分必须按 **video_id**（`train/anchor_distill.py` 里 `video_id()`，
  split-seed=0 → 648 训练 / 163 留出），避免同源片段泄漏。
- **不要对 `/ssd/yanjc` 下的目录执行 `chmod`**——NFS 属性缓存有坑（`chmod 700` 之后连改回 775
  也写不进去，新建目录才正常）。改权限只动文件。
- **不要跑 `claude update`**（共享盘上的 CC 会被写乱）。

## 6. 已知坑

| 坑 | 症状 | 处置 |
|---|---|---|
| **`use_cache` 默认开启** | 循环层重复使用同一 `layer_idx` 时 K/V 往同一 cache 槽追加（40→80→120），结果被污染 / checkpoint 重算报 `CheckpointError` | 循环前向必须 `use_cache=False` |
| 梯度检查点 + 可变 step 状态 | 重算时读到别的步的 LoRA | 见 `train/loop_distill.py` `StepLayer`：step 作为显式参数传进 checkpoint |
| 显存被抢 | OOM，日志里能看到别的进程占着显存 | `train/wait_and_launch.sh <free_mib> <log> <script> <args…>`，`POLL_INTERVAL` 默认 10s |
| 4090 只有 24 GB | 8B bf16 占 17.7 GB；循环训练峰值约 19 GiB，需要 ≥21 GB 空闲 | 用 wait_and_launch 等空卡 |
| `torchaudio` 缺 torchcodec | 空预测 | 用 scipy 读 wav，传 `{"array","sampling_rate"}` |
| `HF_ENDPOINT=hf-mirror.com` 元数据 308 | `huggingface_hub` 报"资源不在 huggingface.co" | 下载时 `HF_ENDPOINT=https://huggingface.co` |
| MMAR 有 3 题金标不在选项里 | `ValueError: X is not in list` | `gold_index()` 过滤 |
| `fix_mistral_regex` | transformers 4.57.6 不认 | 适配器里 try/except 降级 |
| 读出的位置偏置 | A 位被选中 43.1%（均匀 25%） | 报分时给位置平衡准确率；边缘化是唯一验证有效的去偏 |
| MMAR 四选一实际只有 812 条 | 去 gold 后 811 → 训练 648 / 留出 163 | 不要按 1000 算样本量 |

## 7. 常用命令

```bash
PY=/ssd/yanjc/anaconda3/envs/awlt/bin/python

# 零样本读出（MMAR）
CUDA_VISIBLE_DEVICES=4 $PY eval/gen_mmar_readout.py \
  --model-path /ssd/yanjc/models/SALMONN-2-8B --prompt-style generative \
  --out /ssd/yanjc/results/mmar/readout-aligned

# 首 token 读出探针（阶段 0，循环）
CUDA_VISIBLE_DEVICES=5 $PY eval/probes/probe_loop.py \
  --model-path /ssd/yanjc/models/SALMONN-2-8B --n 200 --ks 1 2 4 --rs 1 2 4 \
  --out /ssd/yanjc/results/probe_loop_v2.json

# 蒸馏学生评测
CUDA_VISIBLE_DEVICES=4 $PY eval/eval_anchor.py \
  --ckpt /ssd/yanjc/results/anchor/anchor_seed1.pt --data mmsu
```

## 8. 关键文件

```
eval/readout.py            首 token 读出：题面、标签、softmax
eval/adapters.py           Salmonn2Adapter（forward_logits/readout_with_hidden/score_continuation）
eval/probes/probe_loop.py  阶段 0 循环探针（零训练）
eval/probes/probe_mlp_depth.py  低置信度子集上的线性 vs MLP 探针
eval/analyze_temperature.py 温度标定跨数据集迁移
eval/analyze_reliability.py 可靠性图
train/anchor_distill.py    锚点 token + LoRA + KL 蒸馏（含 --no-anchor 消融）
train/loop_distill.py      阶段 1：可训练的循环（每步独立 LoRA）
train/build_teacher.py     由位置边缘化构造 teacher 并拟合 τ
train/launch_dp.sh         多卡数据并行启动器（gloo）
train/wait_and_launch.sh   等空卡启动（POLL_INTERVAL）
docs/sii-rrsd.md           完整实验记录（§2.7 去偏、§2.8 蒸馏、§2.9 循环）
docs/progress.md           进度表
```
