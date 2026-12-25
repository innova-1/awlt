# 多模态快速结构化决策研究进展

**2026 年 12 月 26 日阶段汇报** · 数据截至 12 月 25 日晚 · 扩展实验已完成 3/8 组，以下统计固定在前 96 段、492 题。

## 这阶段回答了什么问题

同一段视频可能同时被问到“谁在演奏”“听到哪种乐器”“声画是否一致”。我们的目标是让模型共享一次感知结果，为每个问题直接输出候选概率，并决定何时值得读取另一种模态。

1. **多问能否共用感知结果？** 在 3 段视频的八问试跑中，逐题前向合计 42.79 秒，共享前缀后为 5.77 秒，24 次选择全部一致。约 7.4 倍是相对逐题重复前向的比值，不含解码和预处理。尚需与普通批处理和串行缓存复用比较。[试跑记录](jev/av-pilot.md)
2. **什么时候值得补充另一种模态？** 在新增的 96 段视频上，先看画面、再给风险最高的四分之一补声音，答对 376/492 题，比只看多 5 题，比声画全开多 9 题。先听再看则节约约一半时间，代价是比全开少答对 38 题。
3. **多步隐状态更新是否产生了新的推理？** Qwen3-Omni 上，四步更新与首步放大四倍的 438 次测试选择只差 1 次。进一步取消反馈或倒转读层顺序也没有改变有序模型的测试选择。现有证据更支持一次决策修正，尚不足以证明逐步推理。

## 实验一　先看还是先听

采用冻结的 Qwen2.5-Omni-7B。我们从 MUSIC-AVQA v2.0 平衡训练划分另选 256 段、1,307 题，按视频 ID 排除前期 32 段和测试划分，剔除要求额外音轨的题。256 段均已完成独立声画流校验。当前结果仅纳入 3 个三种策略都跑完的分组。

每 32 段先用一种模态答题，把每道题的“1 减最高候选概率”按视频求和。对总和最高的 8 段，实际打开另一条流，再联合答题。全开组从一开始就读两条流。三组共 96 段，按需策略实际读取了 120 条流，全开读取 192 条。

| 输入策略 | 答对 / 492 | 准确率 | 总耗时 | 每段平均 | 每段 P95 |
|---|---:|---:|---:|---:|---:|
| 仅听音频 | 305 | 61.99% | — | — | — |
| 先听，25% 补画面 | 329 | 66.87% | 202.65 秒 | 2.11 秒 | 6.58 秒 |
| 仅看画面 | 371 | 75.41% | — | — | — |
| 先看，25% 补音频 | **376** | **76.42%** | 437.54 秒 | 4.56 秒 | 8.26 秒 |
| 声画全开 | 367 | 74.59% | 452.68 秒 | 4.72 秒 | 9.01 秒 |

仅听、仅看来自第一阶段读出，没有独立整批计时。计时含分离文件的读取、解码、预处理、前向和补读重算，不含一次性拆流、模型加载及排队。每段 P95 不含等待组内排序的时间。分组在两台机器上运行，组内策略使用同一张卡。

**如何解释结果。** 先看方案补声音改对 7 题、改错 2 题，各组净增分别为 2、0、3 题。相对全开耗时只少了 3.34%，因为已处理过的画面还会参与第二次前向。先听方案补画面改对 29 题、改错 5 题，相对全开耗时少了 55.23%，准确率低 7.72 个百分点。若以正确率优先，当前值得保留的是先看方案。若响应预算严格，先听方案值得单独评估。

### 最需要解释的现象

| 题型 | 题数 | 只听 | 先听再看 | 只看 | 先看再听 | 全开 |
|---|---:|---:|---:|---:|---:|---:|
| 音频 | 118 | 90 | 95 | 99 | 100 | 102 |
| 视觉 | 158 | 99 | 111 | 136 | 136 | 132 |
| 声画联合 | 216 | 116 | 123 | 136 | 140 | 133 |

表中为答对题数。连标注为音频的问题，只看画面也比只听多答对 9 题。这可能来自乐器外观和声音的相关性、问题模板或选项偏差。下一步要固定画面替换声音，再做相反方向的替换，逐对核查哪些答案应变、哪些应保持不变。仅凭总体正确率无法说明模型真正理解了声画关系。

## 实验二　推理链能否蒸馏进隐空间

沿用 [SII-Decision 第 6 节](https://arxiv.org/html/2610.03935v1)的双链终点概率与首词 KL 约束。在 Qwen3-Omni-30B-A3B-Thinking 上冻结主干及候选词投影，训练共享残差模块。MMAR 使用原有 706/148/146 题划分，训练目标不使用金标。下表报告学习模块三个种子的均值。

| 方法 | 验证准确率 | 测试准确率 | 90% 放行错误率 ↓ |
|---|---:|---:|---:|
| 同次冻结首词 | 68.24% | 65.75% | 31.30% |
| 双链教师 | 70.95% | 70.55% | 27.48% |
| 独立训练单步 | 68.69% | 66.67% | 29.77% |
| 循环模型一步 | 68.24% | 66.21% | 30.03% |
| 同一权重两步 | 68.24% | 66.89% | 29.26% |
| 同一权重四步 | 67.12% | 68.72% | 28.50% |
| 第一步增量乘四 | 67.57% | 68.49% | 28.75% |
| 第一步匹配四步净更新长度 | 67.12% | 68.72% | 28.50% |

- **幅值对照。** 四步在测试集上比一步高 2.51 个百分点，验证集却低 1.12 个百分点。匹配四步净更新长度后，三个种子共 438 次选择完全相同。这个对照需要先跑四步，仅用于解释机制。
- **新做的层序对照。** 让四步依次读取第 12、24、36 层和末层表示。按层顺序读、固定读各层均值、各步独立读取再合并，三组测试准确率分别为 67.81%、68.04%、67.81%。对有序模型在推理时取消上一步的反馈或逆序读层，两个干预各自均为 0/438 次选择改变。已完成原 18 组和新增 9 组。
- **复现挑战。** 本次 CPU 提取与历史 GPU 首词选择一致率为 88.6%，差异尚未定位。首轮交叉校验失败后，另用本次冻结表示重新计算首词锚点。以上为同次读出对照，旧双链教师继续使用。不能把跨运行差异计为方法收益。

## 正在验证与需要讨论的问题

| 问题 | 当前证据 | 验证办法 |
|---|---|---|
| 补读收益能否复现 | 首批 32 段离线回放先看再听净增 8 题。新增 96 段实测净增 5 题，绝对收益较小 | 固定规则完成余下 160 段，按视频报告配对改对、改错和波动。分开报告新旧批次 |
| 风险和是否受每段题数影响 | 同一 25% 预算下，先听再看按风险和净增 24 题，仅按题数也能净增 20 题 | 已启动双向六档预算回放，比较风险均值、归一化熵、前两项分差、题数和随机选择。只用实测数据讨论速度 |
| 单段输入能否立即决策 | 当前要等 32 段才能排序，批量延迟无法代表在线响应 | 已用旧 32 段冻结两个阈值。主任务后在扩展批次最后 64 段逐条重测，记录实际补读率、准确率和 P95 |
| 多步更新的价值来自哪里 | 重复使用固定表示时，反馈和顺序几乎不改变答案 | 将单步增量放大保留为强基线。只有在追加新时间窗或新模态证据后，才进一步验证多步收益 |

**建议和老师讨论的取舍。** 是否把“同一段声画支持多问时，有限计算应优先分给哪些问题和模态”作为主线？先用匹配成本的单模态、全开和随机补读对照确认收益，再决定是否继续增加隐空间深度。

[实验设计、预算数据和复现方法](jev/dec25.md) · [历史实验结果](results.md) · [MMAR 评测口径](mmar-eval.md)

---

## 历史进展（2026-12-23）

五个实验队列均已正常结束。详见 [分组结果、配对比较和来源](results.md)。

- **Review Token**。MMSU 全量 5,000 题，文本回读 69.42%，音频回读 69.28%，直接答案监督 68.52%。两种回读差异不显著。
- **COCONUT**。676 题增强版 Stage 4 已完成。独立 MMSU 上 K=1 为 68.34%，K=4 为 68.14%。续训 Full2 的 K=3 达 69.00%，ECE 27.91%。
- **C2C**。MMAU-Pro 内部测试 Decision1 为 217/337（64.39%）。Epoch 3 在 MMAR 和 MMSU 上分别落后于同提示基线 5.13 和 11.88 个百分点。Decision1 的迁移结果尚缺。

### 下一轮实验建议

1. 冻结 Decision1 和验证集温度，复用迁移评测的 995 / 5,000 题清单，与同提示 SALMONN、Epoch 3 和分数融合逐题配对。
2. 用相同种子组复跑答案监督、文本回读和音频回读，增加可训练参数量相近的无回读对照。固定训练题号、优化步数和计时条件。
3. 先在训练侧独立验证集拟合温度，再报告域外准确率、ECE、NLL 和延迟。MMSU 仅作测试。

## 早期基线与历史记录

阶段 ①（评测基线）已完成：SALMONN-2-8B 在 MMAR 官方口径下 **62.60%（626/1000）**，
模型卡 64.5，差 1.9pp。demo 网页版可用。

**SII-Decision 复现（论文 arXiv 2610.03935 第 6 节）：第一步成立，第二步不成立。**

- 题面对齐后，首 token 读出 **62.80% vs 生成式 62.60%**（p=0.868，无法区分），
  中位延迟 161 ms vs 230 ms——**未发现显著准确率差异，中位延迟降低 30%**；
- 但模型没有原生 thinking，提示词强制的"先描述再读"把准确率从 72% 拉到 56%
  （50 条，修复 1 / 破坏 9），RRSD 的前提不成立，不进蒸馏训练。

**读出与蒸馏（后续）**

- 位置边缘化（同题按全部选项顺序各读一次再平均）：994 题 **65.49% vs 62.68%**（p=0.011），
  ECE 12.84% → 6.97%，代价 4.3 次前向；
- 锚点 token + LoRA 把它压成 1 次前向：MMAR 留出三种子 **61.76% ± 0.94pp**（基线 60.12%，
  不显著）；MMSU 四选一 **68.64%** vs 生成式 64.46%（论文 69.5）；
- 校准改善（ECE 4.2% vs 15.3%）**大部分可以用一个温度参数事后达到**（基线 14.61% → 7.99%），
  token 的独特贡献未证实；
- 低置信度时回退到边缘化**没有收益**，说明这些题是信息不足，不是算得不够。

详见 [`sii-rrsd.md`](sii-rrsd.md) §2.7–2.8。

## 已完成

| # | 事项 | 结果 | 证据 |
|---|---|---|---|
| 1 | 搭项目骨架与官方代码 | `eval/` 五模块 + `demo/` + `docs/`；`third_party/` 放官方 repo（不入库） | 本仓库 |
| 2 | 准备 MMAR 数据 | meta 1000 条，音频 1000 个 wav（3.5 GB），1:1 对上 | `/ssd/yanjc/Data/audio/mmar` |
| 3 | 找到可用权重 | HF `marcoyang/SALMONN-2-8B`（17 GB，带 auto_map 自定义代码） | `/ssd/yanjc/models/SALMONN-2-8B` |
| 4 | 打通推理管线 | torchcodedc 缺失 → 改用 scipy 读波形；断点续跑误缓存空预测 → 已修 | `eval/adapters.py`、`eval/gen_mmar.py` |
| 5 | 全量评测 | **62.60%（626/1000）**，官方脚本独立复核逐位一致 | `results.md` |
| 6 | 字母→原文归一化 | 640/1000 需展开；文本准确率与字母准确率相等，不虚高 | `eval/normalize.py` |
| 7 | 格式对照实验 | 只回字母由**选项字母标签**诱发，非模型全局习惯 | `docs/mmar-eval.md` §4.5.1 |
| 8 | 网页 demo | FastAPI + 单文件 HTML，支持抽题/上传/自由提问 | `demo/` |
| 9 | SII 阶段 0 探针 | 标签单 token、末位 logits 可用、**无原生 thinking** | `eval/probes/probe_*.py` |
| 10 | SII 链末读出对照 | 提示词强制"先描述再读"使准确率 72%→56%（修复 1 / 破坏 9） | `docs/sii-rrsd.md` §2.3 |
| 11 | SII 零样本首 token 读出（全量，独立题面） | 60.20%，vs 生成式 62.60%，p=0.055；Brier 0.208 | `eval/gen_mmar_readout.py` |
| 12 | 选项位置偏置（置换实验） | A 位被选中 **43.1%**（均匀 25%）；去偏仅回收 1.1pp；内容一致性 61.3% | `eval/probes/probe_bias.py`、`sii-rrsd.md` §2.5 |
| 13 | **题面对齐后的全量对比** | 读出 **62.80%** vs 生成式 62.60%（p=0.868）；中位延迟 **161 vs 230 ms**，全量 2.8 vs 5.2 min | `eval/report_methods.py`、`sii-rrsd.md` §2.6 |
| 14 | 双环境隔离 | `awlt` = transformers 4.57.6（SALMONN）；`/ssd/yanjc/envs/qwen35` = 5.27.1（Qwen3.5），共用 torch 2.9 | `docs/environment.md` |
| 15 | 去偏尝试（换标签/似然/先验除法） | 四套字母表都有偏置（数字最平 +4.0pp）；逐选项似然 44.7–50.8%，远低于读出；先验除法无收益 | `sii-rrsd.md` §2.7 |
| 16 | 位置边缘化 | 994 题 **65.49% vs 62.68%（p=0.011）**，ECE 12.84→6.97；代价 4.3× 前向 | §2.7(e) |
| 17 | 锚点 token + LoRA 蒸馏 | MMAR 留出三种子 61.76±0.94pp（基线 60.12，p=0.386）；MMSU 四选一 **68.64%** vs 生成式 64.46% | §2.8 |
| 18 | 消融：纯 LoRA + CE | 61.35%，平均置信 **94.0%**——CE 把置信度推满，token 的独特贡献未证实 | §2.8 |
| 19 | 可靠性分析 + 温度 | 学生 ECE 4.17%（MMSU）/5.99%（MMAR）；基线温度缩放后可到 7.99%，大部分校准优势可由单参数替代 | `figures/reliability.svg`、§2.8 |

## 早期实验计划（历史记录）

| # | 事项 | 为什么现在做 | 预估 |
|---|---|---|---|
| 1 | **无字母题面全量重跑** | 对照实验显示去掉字母标签即可直接输出原文；若准确率稳定在 62.6% 附近，主线切到无字母口径，`normalize.py` 退为兜底，协议更干净 | 30 min |
| 2 | **读出的置信度校准** | 读出过度自信（置信度 0.727 vs 准确率 0.602），不做校准就没法用于路由或拒答；对齐后与生成式等价（仅 17/19 题分歧），校准后即可直接替换生成式 | 半天 |
| 3 | 题面敏感性（`text_only` / `bare` 全量） | 目前只跑了一种题面，换题面的波动未知 | 各 30 min |
| 4 | demo 增补 | 多轮对话、批量对比、录音（需 HTTPS） | 视需要 |

## 长期

- 音频侧的"判别式读法"可行性（对应视觉侧的答案位置 logits）。
- 与 [jev-latent-loop](../../jev-latent-loop) 的 K/R 机制做对照。

## 已知坑

| 坑 | 症状 | 处置 |
|---|---|---|
| torchcodec 缺失 | 全部空预测，`ImportError: TorchCodec is required` | 改用 scipy 读 wav，传 `{"array","sampling_rate"}` |
| `HF_ENDPOINT=hf-mirror.com` | `huggingface_hub` 报"资源不在 huggingface.co" | 下载时显式 `HF_ENDPOINT=https://huggingface.co` |
| 本地权重无权限 | `/ssd/common/LLMs/SALMONN-2-8B` 是 `srt22:srt22 700` | 改用 HF 同名公开仓 |
| `fix_mistral_regex` | transformers 4.57.6 不认该参数 | 适配器里 try/except 降级 |
| 断点续跑缓存空预测 | 报错的题被当成"已完成" | 只认非空预测 |
| 浏览器禁用麦克风 | `http://` 下 `getUserMedia` 不可用 | 上传文件；录音需 HTTPS |

## 2026-12-18 新增：looped transformer 5 折 CV（812 条 OOF）

- 5 折训练（k=4 R=4 LoRA r=4；f2/f4 因 6 epoch 未收敛重训到 12 epoch），合并 812 条 OOF：
  R=1 61.08% / R=2 60.84% / R=3 60.34% / R=4 59.85%；ECE 25.5% → 2.6%（R=4）。
- oracle 75.00%（+13.92pp headroom），但置信度路由在留出半切/嵌套 CV 下不超过固定 R=1
  （maxprob→R4：−0.20±0.91pp，胜率 43%）。详见 [`loop-cv5.md`](loop-cv5.md)。
- 隐状态置信度探针（train 648 拟合）在 163 条留出上 AUROC 0.722 vs maxprob 0.693，
  但路由收益未超 maxprob。

### 2026-12-18 下午追加：联合训练 / 隐空间思考

- 联合训练（CE 深监督 + 平均分布 CE + 置信头 BCE，5 折 OOF）：R1 61.82%（ECE 7.59%），
  R2–R4 降到 60.10/58.50/55.30，ens4 59.98%，置信头 AUROC ~0.55；见 `loop-cv5.md`。
- 隐空间思考（替代 looped）：
  · 隐状态迭代精炼（`train/latent_refine.py`）：base 62.81% → 最优 62.19%，负结果；
  · 隐空间思考 token（`train/latent_thought.py`，Coconut 式）：fold0 5 epoch 为
    r1 30.72% / r2 59.04% / ens 59.64%，+10 epoch 续训中。
- 路由信号搜索 + oracle logits 分析 + 路由模块：`eval/search_routing_signals.py`、
  `eval/analyze_oracle_logits.py`、`eval/train_routing_module.py`；结果已记入 `loop-cv5.md`。

### 2026-12-20：COCONUT 式 thought→answer 与 Qwen3-Omni-Thinking 评测

- COCONUT 式 thought→answer（`train/latent_thought_gen.py`，fold0，4 个隐状态反馈步 +
  生成答案 token，6 epoch，LoRA r=4）：官方 string_match 60.24%（100/166），
  格式 100% 合法；对比生成式基线 63.86%、上一版 latent_thought 61.45%、loop R1 60.24%——无提升。
- Qwen3-Omni-30B-A3B-Thinking MMAR（`eval/gen_mmar_qwen3omni_vllm.py`，vLLM 0.11.2，
  TP=2，greedy，letter_text preset，官方 string_match）：**62.70%（627/1000）**；
  36 条达到 max_new_tokens=2048 截断（stop-only 64.73%，624/964）。
  分模态：speech 73.47、mix-sound-speech 73.85、music 43.20、sound 53.94；
  分类型：Semantic 69.90、Perception 57.18、Signal 60.47、Cultural 58.16。
  同题面 SALMONN-2-8B 零样本基线 62.6%（626/1000）。
  HF generate 版（`eval/gen_mmar_qwen3omni.py`）约 240s/题，vLLM 版约 1.94s/题。

### 2026-12-20：Qwen3-Omni-Thinking 复现 General Decision Models（arXiv 2610.03935 §6）

对象：Qwen3-Omni-30B-A3B-Thinking × MMAR（815 道 4 选项题，官方 string_match）。
产物在 `/home/yanjc/awlt_results/`（/ssd/yanjc 当日写入 ENOSPC，暂存本地盘）。

- First-Token Decision Readout（无 chat、题面 + "The correct answer is ("，vLLM
  structured_outputs.choice 限制到 A/B/C/D）：
  · direct_plain 66.87%（545/815），conf 0.835，ECE ~0.160；
  · direct_chat 66.75%，direct_letter 67.36%；
  · 生成式答案同子集 62.09%（首 token 读出 +4.8pp，复现"读出优于生成"）。
- Thinking 链末读出（接 greedily 生成的 reasoning 链）：
  · chain_end 64.17%（conf 0.987，ECE ~0.306），chain_plain 64.42%，chain_letter 64.29%，
    chain_natural 65.40%；相对 direct 修复 88 / 破坏 110——**thinking 未修复读出反而净损伤**，
    与论文"几乎只修不坏"相反。
- 2 条采样链（temp 0.6, top_p 0.95, top_k 20）链末平均 teacher q̄：
  66.38%（541/815），conf 0.876，ECE ~0.183；vs direct 修复 88 / 破坏 92，
  链间预测一致 617/815。
- RRSD 自蒸馏（`train/rrsd_qwen3omni.py`，LoRA r=16 只挂 thinker 文本层
  attention q/k/v/o，手写 LoRA；CE(q̄,p_θ)+0.05·KL(p0‖p_θ)；video_id 分
  train 563 / val 122 / test 130；batch 8 + grad_ckpt，~4.7s/条）：
  · eval 前 student(HF) val 63.93% test 69.23%，合并 66.67%；
  · ep1：val 64.75% / test 71.54%，合并 68.25%，conf 0.734，ECE val 0.111 / test 0.045；
    teacher 合并 67.46%，p0(vLLM) 合并 69.05%；
  · ep2：val 63.11% / test 70.77%（过拟合，保存 ep1）。
  · 结论：蒸馏没有超过直接读出（−0.8pp vs vLLM p0，+1.6pp vs HF base），
    但**校准显著变好**（ECE 0.194→0.045~0.111，Brier 0.227→0.166~0.182）。
- 备注：同模型 HF forward 与 vLLM readout 预测一致率 90%（110/122, 117/130），
  精度差约 2-3pp（后端数值/预处理差异），跨后端比准确率需谨慎。

### 2026-12-20 晚：按论文 F.1/F.2 设置重做 Qwen3-Omni 复现（修正版）

对照原文修正了 prompt 模板、teacher/student 对齐、thinking 参数、链过滤、p0 来源与
训练配置（`train/rrsd_paper_qwen3omni.py`，产物在 `/home/yanjc/awlt_results/`）：

- F.1 模板（State/Question/Options + "The correct answer is ("），全部 1000 题 2–6 选项：
  · direct_plain 65.5%（655/1000；4-choice 815 为 66.01%），direct_chat 65.6%；
  · HF p0（同 prompt 同前向）：65.2%（652/1000；4-choice 65.64%）。
- 论文 thinking 参数（同 body 的 chat 包装开 thinking，temp 1.0，max 4096，每题 2 链，
  平均 683.5 tokens，38/2000 链无 </think>、45 条 length 截断）：
  · teacher q̄ 68.0%（680/1000；4-choice 67.48%），相对 HF p0 修复 114 / 破坏 86
    （净 +28），相对 vLLM direct 修复 115 / 破坏 90 —— **thinking 提升读出复现了**。
  · 单链读出 conf ~0.98、ECE ~0.27–0.28；两链平均 conf 0.862、ECE 0.156。
  · 两链 top 一致 730/1000；按论文 F.4 过滤（完整且一致）后 711 题，teacher 76.51%
    （筛选子集，偏乐观）。
- 修正版 RRSD（LoRA r=64 α=128 attention-only，lr 5e-5，3% warmup+cosine，1 epoch，
  batch 8 + grad_ckpt，HF p0 锚定，train 503 / val 148 / test 146）：
  · 学生蒸馏前 val 69.59% / test 67.81%（合并 68.71%），conf .846/.872，ECE .136/.177；
  · ep1 val 71.62% / test 67.81%（合并 69.73%），conf .795/.817，ECE .117/.130，
    Brier .172/.195；p0 合并 68.71%（val 67.57 / test 69.86）；
  · ep1 vs base 配对 +7 题（McNemar p≈0.70），vs p0 +3 题（p≈0.74），不显著；
  · 有 teacher 的 208 题子集：base 75.0% / ep1 76.9% / p0 75.0% / teacher 78.4%
    （ep1 回收了约 57% 的 teacher 相对读出的差距）；
  · 校准明显改善（ECE、Brier 均下降）。
- 遗留偏差：LoRA 只挂 attention（MoE 专家 MLP 挂 LoRA 参数量不可行），训练集仅 503 题
  （论文 39,279），Qwen3-Omni 3B 激活 vs Qwen3.8-27B dense，任务为 MMAR 音频。

### 2026-12-20 晚追加：修正版 RRSD 3-epoch 调度（best ep1）

- 同样 503 train / 148 val / 146 test，LoRA r=64 α=128，lr 5e-5 warmup+cosine 跨 3 epoch：
  · ep1（best val，保存 `rrsd_paper_qwen3omni_e3.pt`）：val 74.32% / test 69.18%
    （合并 71.77%，211/294），conf 0.771/0.792，ECE 0.075/0.102，Brier 0.171/0.174；
  · ep2/ep3：val 73.65 / 73.65，test 67.81 / 67.81（过拟合）。
- 配对：ep1 vs base +21/-12（p=0.163），vs p0 +26/-17（p=0.222）；合并 71.77% vs
  base/p0 68.71%（+3.1pp）。
- 有 teacher 的 208 题（val 103 + test 105，完整且两链一致）子集：
  base 75.0% / p0 75.0% / transformer student 78.37% / teacher 78.37%（学生追平 teacher，
  +7 题）；ep1 ECE 0.089/0.110 vs teacher 0.151/0.175。

### 2026-12-21：RRSD best ckpt 的 MMSU 域外评测 + SALMONN KV 注入底座 Qwen3-8B

**MMSU（5000 题，4 选 1，论文 F.1 题面，HF 读出；`eval/probes/eval_rrsd_mmsu.py`）**
- base 66.74% vs `rrsd_paper_qwen3omni_e3.pt` 66.84%（n=5000，配对 189/194，p=0.838）
  —— **域外准确率无提升**；
- 校准明显改善：conf 0.875→0.806，ECE 0.185→0.124，Brier 0.224→0.184；
- 分任务异质：synthetic_speech_detection +12.9pp、total_speaker_counting +6.7pp；
  dialogue_turn_counting −11.1pp、background_scene_recognition −6.4pp。

**SALMONN-2 KV → 底座 Qwen3-8B（`eval/probes/kv_inject_*.py`）**
- 已确认 SALMONN-2 的底座是 Qwen3-8B（不是 Qwen2.5）：36 层 / hidden 4096 /
  8 KV heads / head_dim 128，与 `/ssd/common/LLMs/Qwen3-8B` 同构。SALMONN 的
  "KV 状态" = 底座 LLM 在 [音频+题面] 上的 past_key_values（音频经 connector 拼进
  input embeddings，不是独立编码器 KV）。
- 首 50 题（含 pilot）：SALMONN direct 71.43% / KV-direct(Qwen3-8B) 79.59% /
  KV-chain（thinking 链末读出）77.55%；链内容确实基于音频（如准确复述对话内容）。
- 全量 MMAR（994 道可评分题，同题面同读出，官方 gold 匹配）：
  · SALMONN 自身 direct 59.66%；KV 注入 Qwen3-8B direct **62.98%**（+3.32pp，
    配对 修复79/破坏46，p=0.004）；conf 0.727→0.773，ECE 12.7%→13.1%；
  · 全量 thinking 链生成（1000 题，贪心 max 1024，KV 注入）正在跑，~4h。

### 2026-12-21：全量 MMAR（994 题）SALMONN KV 注入 Qwen3-8B 三种读出终版结果

| 读出 | 准确率 | conf | Brier | ECE |
|---|---:|---:|---:|---:|
| SALMONN-2 direct | 59.66% | 0.727 | 0.208 | 0.127 |
| KV-direct（Qwen3-8B + SALMONN KV） | 62.98% | 0.773 | 0.214 | 0.131 |
| KV-chain（thinking 链末读出） | 63.28% | 0.975 | 0.346 | 0.300 |

- KV-direct vs SALMONN direct：修复 79 / 破坏 46，p=0.004，+3.32pp；
- KV-chain vs KV-direct：修复 123 / 破坏 120，p=0.898 —— **链没有超过 KV 直接读出**；
- KV-chain vs SALMONN direct：修复 161 / 破坏 125，p=0.038（主要增益来自音频 KV 注入本身）；
- 链 116/994 在 1024 token 截断，平均 488 tokens；排除截断 n=878：SALMONN 61.73 / KV-direct 64.69 / KV-chain 65.15。

**C2C-lite 探针（`train/c2c_sii4b.py`，SALMONN KV → SII-Decision-4B，8 个 full-attn 层，rank64）**
- text-only SII-Decision-4B MMAR 40.34%（n=994；split val 40.54 / test 35.86）；
- fuser 训练 10 epoch 迅速过拟合：ep1 val 39.19/test 40.69，ep2 起 val 掉至 23–30%、ECE 0.65；
  需要更小可训练参数/强正则（只训 gate 或加 dropout）才值得继续。

### 2026-12-21 晚：looped oracle（75%）进一步分析（`loop_cv5_oof_e12.per_r.json`, n=812）

- 分折 oracle：75.3 / 77.7 / 74.6 / 76.1 / 71.2（n=155–169，稳定，不是单折拉高）。
- 有效独立尝试数 ≈ **1.47**：若 R1(61.08%) 的 4 次尝试独立，oracle 应 ≈97.7%，实际 75.0%——
  R2–R4 高度相关，多步循环没有提供独立证据。
- oracle 随 R 累加：R1 61.08 → (1,2) 67.61 → (1,2,3) 71.31 → (1..4) 75.00。
- 可用选择器都停在 ~62%：ens2 61.58 / ens3 62.44 / ens4 62.56 / 多数投票 62.56 /
  置信度加权 62.19 / argmax_R conf 61.82 / argmin_R entropy 61.58 / log-mean 62.68。
- 分歧分层（R2–R4 与 R1 不同的个数）：0 个 n=511 acc 73.8；1 个 n=127 R1 40.9、ens4 41.7、
  oracle 73.2；2 个 n=100 R1 43.0、ens4 42.0、oracle 80.0；3 个 n=74 R1 32.4、ens4 48.7、oracle 79.7
  → 分歧能标出高 headroom 题（oracle ↑），但**方向不可靠**（R1 在这些层仍高于 ens4）。
- gold 排名分解（R1）：rank2 n=151 → oracle 51.0%；rank3 n=101 → 25.7%；rank4 n=64 → 15.6%。
- 轨迹特征 AUROC（预测 fixable）：R1 maxprob 0.209（反）、R1 entropy 0.792、平均 posterior drift 0.808、
  R2–R4 与 R1 分歧数 0.885；但按 drift 前 50% 切 ens4 仍只到 62.68%（+1.6pp）。
- 结论：oracle 13.9pp 的 headroom 主要是“模型改主意时偶尔改对”，没有可兑现的号；要接近它需要
  **外部 verifier / 独立证据源**，而不是同层循环。
- MMAU-Pro：KV 抽取完成（3372 题，<=180s，75GB）；C2C 官方配方训练已启动
  （`train/c2c_mmaup_sii4b.py`，train 2698 / val 337 / test 337，151M 参数 C2CProjector×8）。

### 2026-12-21 傍晚：oracle 75% 的实现路径分析（loop CV5 OOF，n=812）

- 候选并集 oracle 很容易超过 75%：loop R1–4 75.00%；+teacher 78.20%；
  +salmonn direct 77.22%；+kv-direct 77.71%；+kv-chain 83.25%；
  loop+teacher+salmonn+kvdirect+kvchain 85.96%。
  Qwen3-Omni RRSD student 与 loop 重叠 240 题：Omni 71.25%、loop R1 60.83%、
  oracle(loop+Omni) 88.33%。
- 但可兑现的选择器仍停在 63–66%：ens4 62.56%；8 源概率求和 66.26%；
  majority vote 63.18%；5 折 stacking LR（log-prob 特征）65.64%。
- 隐状态探针（loop_k4_r4.hidden.pt，648/163）：test R1 58.28%、ens4 59.51%、
  oracle 71.78%；linear probe 选 R 全部选到 R4（60.12%），直接 4 类探针 23.9%，
  线性隐状态探针不可行（与之前 conf probe AUROC≈0.55、router AUROC 0.843 一致）。
- 结论：要真的 >75%，缺的不是候选（候选池已到 86–88%），而是 verifier/选择器。
  可行方向：(1) 用更强音频模型（Qwen3-Omni/Qwen3.8-27B）做 candidate verifier；
  (2) 直接用 Qwen3-Omni RRSD student（自身 71.8%）+ loop 联合置信融合；
  (3) 训练非线性 verifier（候选条件化，跨模型一致性特征）而非线性 probe。

### 2026-12-21 晚：loop 模型的循环位移去偏评测（`eval/eval_loop_cyclic.py`）

5 折 CV checkpoint（fold2/4 用 e12 版本，与 OOF per_r.json 同源）逐题做 k=4 次选项循环位移，
R=4 读出后按内容对齐平均（位置边缘化），合并为 812 题 OOF：

| 读法 | 准确率 | 平均置信 | ECE |
|---|---:|---:|---:|
| R1（基线） | 61.08% | 0.864 | 0.2553 |
| R4 | 59.85% | 0.603 | — |
| ens4 | 62.56% | — | — |
| **cyclic 位置边缘化** | **64.90%** | 0.571 | **0.0793** |

- cyclic vs R1：修复 91 / 破坏 60，**McNemar p=0.0144**，+3.82pp —— 统计显著；
- oracle（R1–4 任一对）不变：75.00%；R1–4 ∪ cyclic → 78.45%；
- 轮换一致性更正（12 月 23 日复核）。四次都预测同一字母的有 32/812（3.94%）。将第 r 次轮换的预测位置 j 映射回 (j−r) mod 4 后，四次都选择同一答案内容的有 394/812（48.52%）。内容一致组的聚合准确率为 82.23%，其余 418 题为 48.56%。原聚合概率已正确对齐，64.90% 无需修改。
- cyclic 平均每次预测消耗 k×4 前向 ≈ 4 倍延迟。

结论：仅修正 C 偏置（位置边缘化）就能把 SALMONN loop 读出从 61.08% 拉到 64.90%
（p<0.02），已高于 ens4 的 62.56%，且 ECE 从 0.26 降到 0.08；但 oracle 并集上限
（75%→78.45%）只是新增一个额外候选，选择器难题依然存在。

### 2026-12-21 晚：隐空间思考方法族对比（PPLT vs loop vs cyclic，n=812 OOF）

| 方法 | 机制 | 准确率 |
|---|---|---:|
| loop R1 | 串行重复最后 4 层，无输入扰动 | 61.08% |
| loop ens4 | 4 步概率平均 | 62.56% |
| PPLT（并行 slot tokens，K=4，learned 选择头） | 单次前向、静态 slot 嵌入、锚点汇聚 | **64.41%**（5 折 OOF） |
| cyclic（选项循环位移边缘化） | 4 次串行前向、外部结构扰动 | **64.90%** |
| Qwen3-8B kvdir / kvchain | 跨底座独立证据 | 62.32 / 62.93% |

关键结论：
- **PPLT 与 cyclic 的 oracle 并集 = 74.88%，几乎等于 loop R1–4 的 oracle 75.00%**；
  二者各自独救/未救的题数也对称（66 vs 65）。三种"隐空间思考"访问的是
  **同一个可救题集合**——它们只是同一底层表征的不同扰动方式，互相之间没有
  新增可救题（新增候选只能来自跨模型证据：qdir/qchain 把 oracle 抬到 83–84%）。
- PPLT 与 cyclic 的预测一致率 71.4%，置信 Spearman 相关 0.637：PPLT 学到的
  slot 嵌入 ≈ 在模型内部近似"位移平均"（去偏），不是新推理。
- 融合：2×PPLT+2×cyclic+qdir+qchain = **68.10%**（n=812，超过此前最优 67.0%）；
  oracle(loop R1-4 ∪ PPLT ∪ cyclic ∪ qdir ∪ qchain) = 87.68%。
- 三方一致（PPLT==cyclic==qchain）436 题，准确率 83.94%；PPLT==cyclic 一致 580 题
  准确率 76.21%，分歧 232 题两者都只有 ~35%。

### 2026-12-22：Coconut 显式→隐式课程训练（`train/coconut_salmonn.py`，fold0，n=166）

借鉴 Hao et al. 2024（Coconut）：stage 0 显式 CoT SFT；stage k 把 CoT 最后 k 段替换为
k 个连续 thought（上一步末位隐状态→下一步输入嵌入，无语言 token），前面显式段 teacher-forcing。
教师链来自 `/home/yanjc/awlt_results/kv_mmar/chain_rows.json`（Qwen3-8B + SALMONN KV 贪心，
812 题，链准确率 62.9%，非截断且答对 464 条；fold0 训练 ~371 条）。
LoRA q_proj r=4，每阶段重开 AdamW（lr 1e-4），约 10 min/stage。

| stage | mode | acc（fold0 test，n=166） |
|---|---|---:|
| 0 | prefix（全显式 SFT） | 52.41% |
| 1 | prefix | 57.23% |
| 1 | latent_only | 47.59% |
| 2 | prefix | 60.24% |
| **2** | **latent_only** | **61.45%** |
| 3 | prefix | 61.45% |
| 3 | latent_only | 60.84% |
| 4 | prefix | 61.45% |
| 4 | latent_only | 60.84% |

- stage2 latent_only 61.45% 已超过 loop R1（fold0 60.24%），与 latent_thought/latent_thought_gen 持平。
- stage3/4 饱和（60.84%），说明当前 LoRA r=4 在 2 个 thought 附近达到容量上限。
- stage0 只有 52.41%（训练集 ~371 条，显式 CoT SFT 本身就欠拟合），需要更多 epoch 或更大 LoRA。
- 下一步：(1) 5 折 OOF；(2) 增大 LoRA r=8/16 或 stage0 epoch 增到 4；(3) 对比 latent_only stage2
  与 cyclic/PPLT（同在 fold0 test 166 题上）——方向更清晰后再跑全折。

### 2026-12-22：C2C MMAU-Pro 训练（再次启动）

首次跑出现 KeyError：prep 阶段有 1 条（d24b98c4-...）被 try/except 跳过，
但 `train_ids` 在 prep 前生成包含了该 id，导致训练循环崩溃。
修复：`train_ids` / `val_ids` / `test_ids` 在 prep 后过滤掉不在 `examples` 中的 id。
同时修复 `loss_sum += float(loss)` 应加 `.item()`（消除 requires_grad 警告）。
Prep 耗时 5567s（约 93 min）处理 3372→3371 条；等 GPU 空闲后重启。

### 2026-12-22 续：Coconut 全量训练（Hu 式 vs 5 折）、C2C 两次崩溃根因、Qwen3-14B 下载

**Coconut train-all（LoRA r=8，stage0 4 epoch，464 条训练 / 812 评测）**
- 812 全集：s0 56.28 / s1 58.00 / s2 63.30（latent 62.68）/ s3 65.89（64.90）/ s4 69.33（68.72）
- 但 464 条是训练集内样本，stage0 in-sample 已 93.5%（记忆）；真正留出的是 348 条
  （链错或截断的难例，SALMONN direct 36.78 / loop R1 39.37 / cyclic 41.95 / PPLT 42.82）：
  s0 6.61 / s1 latent 29.02 / s2 latent 38.79 / s3 39.66 / s4 latent 40.23，仅与 loop R1 持平。
- 结论：464 条正确链不足以支撑全量训练，全量训练=记忆。需要扩大正确链数据（Qwen3-14B
  教师 + 采样/拒绝采样），5 折 OOF（fold0 stage2 latent_only 61.45%）仍是最公平的估计。

**C2C MMAU-Pro（train/c2c_mmaup_sii4b.py）**
- 第二次崩溃在 epoch1 结束进入 evaluate 时：`projectors.eval()` 后官方 C2CProjector
  走 `key_gate = (key_gate_logit > 0).float()` → 输出 fp32；官方 RosettaModel 写回
  bf16 cache 时 copy_ 隐式 cast，而我们的 FusingCache 直接做算术把 cache 提成 fp32
  → sdpa dtype 报错。修复：proj 输出 `.to(keys.dtype)`。smoke --eval-only 通过。
- 加了预处理缓存 `c2c_mmaup_examples_v1_all.pt`（`--no-reuse-prep` 可禁用），
  多卡时 rank0 建缓存、其余 rank barrier 后加载，避免每次重跑 2h prep。
- KeyError 根因：prep 前按 keep 生成 split ids，prep 跳过 1 条后训练循环 KeyError；
  已改为 prep 完后再按 `examples.keys()` 切分（对齐官方先建 dataset 再切分）。
- 修复后重启命令被用户打断，当前未运行。

**Qwen3-14B**
- 本地 /ssd/common/LLMs 只有 Qwen3-14B-FP8；已下载 BF16 到 `/ssd/common/LLMs/Qwen3-14B`
  （28G，8 shards + tokenizer，curl+proxy 脚本 `tools/dl_qwen3_14b.sh`，hf_hub 走 xet 失败）。
- Qwen3-14B 与 SALMONN 底座 Qwen3-8B 的 KV 头/头维相同（8 heads × 128），层数 40 vs 36、
  hidden 5120 vs 4096；可先做 layer 对齐直接注入 SALMONN KV 测 direct 读出，再加 projector。

### 2026-12-22 下午：Qwen3-14B 教师三条路径测试 + 8B 采样拒绝采样

**Qwen3-14B（/ssd/common/LLMs/Qwen3-14B，28G BF16）**
- ① SALMONN KV 按层最近邻直接注入 14B，direct 读出（`eval/probes/kv_inject_qwen14.py`，50 题）：
  **32.0%**（同 50 题 8B direct 62% / 8B kv-chain 64%）——跨模型 KV 空间不兼容，直接注入失败。
- ② 14B 文本 + 8B 链音频描述作上下文，direct 读出（`qwen14_text_from_chain.py`，50 题）：
  **62.0%**，与 8B kv-chain 64% 持平。
- ③ 14B 文本 + 8B 链描述 + thinking 生成（10 题）：**60.0%**（6/10），逐题预测与 8B chain
  完全相同（6/10）——14B 在复述描述里的结论，信息瓶颈在描述不在推理模型；~16s/题。
- 结论：14B 走这两条廉价路径无增益；要用 14B 必须训 C2C 式 SALMONN→14B projector（40 层全 attention）。

**8B 采样 + 拒绝采样扩充教师链（`eval/probes/kv_sample_chains.py`）**
- 目标：812 题中现有链答错或截断的 348 题（301 答错 + 47 截断但答对），每题采样 4 条
  （T=0.7, top_p=0.9, max_new_tokens=768），用链尾 "The correct answer is (" 读出判对错，保留答对的链。
- 已启动后台任务（GPU 5，单进程，日志 `awlt_results/log/sample_chains.log`，输出
  `awlt_results/kv_mmar/sampled_chains/shard0.jsonl`），预计 6–8h（冒烟 2 题×2 采样 105s）。
- 完成后：正确链覆盖 464 → 预计 600–700 条，可重跑 Coconut 训练/5 折 OOF。

### 2026-12-22 下午续：代码检查与修复

- C2C `total_steps` 多卡 bug：原来按全局 train_ids 算（1014 步），每 rank 实际只做
  169 步/epoch（3 epoch=507 步）→ linear scheduler 只衰减一半、gate 温度 anneal 慢一倍。
  已改为 per-rank：`steps_per_epoch=ceil(ceil(N/ws)/accum)`，`total_steps=steps_per_epoch*epochs`。
- C2C 多卡步数不一致死锁风险：shard 差 1 时 ceil(len/accum) 可能不同 → 改为把每个 rank
  的 shard 补齐/截断到 `steps_per_epoch*accum`。
- C2C `[before] val` 在 rank0 重复跑两次 evaluate → 合并为一次。
- 之前已修：prep 后切分（KeyError）、eval dtype fp32 cast、gloo barrier 30min 超时
  （改轮询缓存 + timeout 6h）、prep 缓存。
- Coconut `--train-all` 评测增加 heldout/in-sample 自动分报（避免 in-sample 虚高）。
- `tools/merge_sampled_chains.py`：合并贪心链+采样链，只保留正确且未截断，每题选最短；
  另输出全部正确链 jsonl。测试（55/348 题已采）：rescue 37 题，全集 good 464→501（812 有效题）。
- 采样脚本加答案行提前停止（链长中位数 304 vs 489，~40s/题）；早停正则不覆盖
  "the answer is (X)" 写法（无碍筛选）。
- Qwen3-14B 三条路径结论：直接注入 32%（失败）、文本描述 62% vs 8B 64%（无增益）、
  thinking 60% 且逐题复述 8B 结论（无增益）。

### 2026-12-23 复评完成

单卡复评替代旧多卡汇总。COCONUT 深度、回读和 C2C 迁移结果已按题号核对，见 [实验复核](results.md)。

### 2026-12-24  决策风险、回读消融与多模态 Jev

[阶段复盘与研究路线](jev/多模态Jev研究复盘与路线.md)汇总了深度、专用位置、匹配损失和分层回读实验。
[固定放行比例复算](jev/jev_risk90.csv)包含 32 行数据，基于原始预测逐种子排序。
MMSU 放行 4500 题，Focus 平均少错 110 题。MMAU-Pro 短音频子集放行 1066 题，Focus 平均多错 7 题。
两组都已用于探索。下一轮固定音视频来源，分别验证联合证据、共享计算与复核风险。

### 2026-12-24  多模态 Jev 首批声画对照

[实验代码与复现](../eval/avjev/README.md)使用训练划分中未出现在平衡测试集的数字视频 ID。
E1 在 40 号机完成 32 段、177 题的校验和解码。17 题缺少原始 question_id，统一使用视频 ID 与题序作为唯一键。
41 号机完成六路输入检查与全部配对校验。脚本版本 fde0f12eaa36。其中 4 题指定额外音轨，原声批次仅用于计时，计分 173 题。多数答案基线为 85/173。
E2 至 E4 使用冻结模型，结果按完整配对片段汇总。错配只检查输出敏感性。未人工重标前不计算错配准确率。

### 2026-12-24  首批声画推理完成

[32 段声画试验](jev/av-pilot.md)覆盖 173 道有效题和三段八问共享前缀对照。
在完整运行目录用 `python3 paired.py` 校验六路预测和片段级配对结果。按片段预算选取部分联合输出仅为离线模拟。
