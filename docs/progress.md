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
