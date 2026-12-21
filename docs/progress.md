# 进度

> **用途**：只记"做完了什么、正在做什么、接下来做什么"。
> 协议与细节见 [`mmar-eval.md`](mmar-eval.md)，数字与判读见 [`results.md`](results.md)。
> **更新规则**：每完成一个实验或做出一个决定，追加一行。

## 当前状态

阶段 ①（评测基线）已完成：SALMONN-2-8B 在 MMAR 官方口径下 **62.60%（626/1000）**，
模型卡 64.5，差 1.9pp。demo 网页版可用。

**SII-Decision 复现（论文 arXiv 2610.03935 第 6 节）：第一步成立，第二步不成立。**

- 题面对齐后，首 token 读出 **62.80% vs 生成式 62.60%**（p=0.868，无法区分），
  中位延迟 161 ms vs 230 ms——**同等准确率、延迟约降一半**；
- 但模型没有原生 thinking，提示词强制的"先描述再读"把准确率从 72% 拉到 56%
  （50 条，修复 1 / 破坏 9），RRSD 的前提不成立，不进蒸馏训练。

**读出与蒸馏（后续）**

- 位置边缘化（同题按全部选项顺序各读一次再平均）：994 题 **65.49% vs 62.68%**（p=0.011），
  ECE 12.84% → 6.97%，代价 4.3 次前向；
- 锚点 token + LoRA 把它压成 1 次前向：MMAR 留出三种子 **61.76% ± 0.94pp**（基线 60.12%，
  不显著）；MMSU 全量 **68.64%** vs 生成式 64.46%（论文 69.5）；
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
| 17 | 锚点 token + LoRA 蒸馏 | MMAR 留出三种子 61.76±0.94pp（基线 60.12，p=0.386）；MMSU 全量 **68.64%** vs 生成式 64.46% | §2.8 |
| 18 | 消融：纯 LoRA + CE | 61.35%，平均置信 **94.0%**——CE 把置信度推满，token 的独特贡献未证实 | §2.8 |
| 19 | 可靠性分析 + 温度 | 学生 ECE 4.17%（MMSU）/5.99%（MMAR）；基线温度缩放后可到 7.99%，大部分校准优势可由单参数替代 | `figures/reliability.svg`、§2.8 |

## 进行中

- 无。

## 下一步（短期，按优先级）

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
