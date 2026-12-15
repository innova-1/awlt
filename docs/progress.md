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

详见 [`sii-rrsd.md`](sii-rrsd.md)。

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
| 11 | SII 零样本首 token 读出（全量） | **60.20%**，vs 生成式 62.60%，p=0.055；Brier 0.208 | `eval/gen_mmar_readout.py` |

## 进行中

- 无。

## 下一步（短期，按优先级）

| # | 事项 | 为什么现在做 | 预估 |
|---|---|---|---|
| 1 | **无字母题面全量重跑** | 对照实验显示去掉字母标签即可直接输出原文；若准确率稳定在 62.6% 附近，主线切到无字母口径，`normalize.py` 退为兜底，协议更干净 | 30 min |
| 2 | 读出与生成式的互补性分析 | 60 题只有读出对、84 题只有生成式对，错误集合不同；先做置信度校准（当前 0.727 vs 0.602），再看能否按置信度路由 | 半天 |
| 3 | 题面敏感性（`text_only` / `bare` 全量） | 目前只跑了一种题面，换题面的波动未知 | 各 30 min |
| 4 | `video-SALMONN-2-Pro-8B` 接入 | 音视频线对照，看音频推理是否被视觉 pretrain 拖累 | 1 天（含下载） |
| 5 | demo 增补 | 多轮对话、批量对比、录音（需 HTTPS） | 视需要 |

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
