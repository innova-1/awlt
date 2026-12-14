# MMAR 评测协议

> 状态：骨架完成，等待 SALMONN-2-8B 权重到位后跑冒烟。
> 目的：复现 SALMONN-2 模型卡自报的 **MMAR 64.5**，作为音频侧新的基线零点。

## 1. 基准事实（已核实）

| 项 | 值 |
|---|---|
| 题数 | 1,000 |
| 选项数分布 | 4 选 1：815；2 选 1：171；3 选 1：10；5 选 1：3；6 选 1：1 |
| modality | speech 294 / mix-sound-speech 218 / music 206 / sound 165 / mix-* 117 |
| category | Semantic 412 / Perception 404 / Cultural 141 / Signal 43 |
| 语言 | en 554 / zh 93 / 未标注 320 / 其余多语 |
| 音频 | `mmar-audio.tar.gz` 2.98 GB → 解包 3.5 GB，1,000 个 wav |

数据自检（`eval/mmar_data.py` + 手工核对）：

- meta 的 `audio_path` 与解包文件 **1,000/1,000 全部对上**，无缺失、无重名 id。
- 6 条 `answer` 与 `choices` 字符串不完全相等（换行、尾空格、选项被截断）。
  官方 scorer 走 token 级匹配，把这 6 条各自的 `answer` 当预测喂进去仍然全部命中，
  因此**不做修正**，保持与官方数据一致。

## 2. 计分：官方口径，不重写

`code/evaluation.py` 的判定是 `string_match`：

1. cond1：`answer` 的所有 token 都出现在预测里；
2. cond2：预测不含任何"仅属于干扰项"的 token（与答案共享的词不算）。

`eval/score_mmar.py` 直接 import 这个函数，只负责汇总成 json，
并额外跑一遍官方脚本交叉核对，确认没有偷改口径。

**由此得到一条硬约束：题面必须问出选项文本。**
如果模型只回 "B"，cond1 必然失败，记 0——那测的是输出格式，不是音频理解能力。
MMAR 官方没有规定题面（README 只定义计分），所以这是本项目的设计选择，必须写清楚。

## 3. 题面（本项目自定，四套预设）

MMAR 不提供官方 prompt，因此题面是本项目变量之一。`eval/prompts.py` 里四套：

| preset | 指令 | 用途 |
|---|---|---|
| `letter_text`（默认） | Answer with the option's letter and its full text. | 主线；字母给定位锚，原文保证可计分 |
| `text_only` | Answer with the correct option's full text only. | 检验"要求字母"是否干扰输出 |
| `bare` | （无指令） | 最接近不调教的对照 |
| `options_first` | 同上，选项在前 | 检验顺序敏感度 |

规则：**所有被对比的模型用同一 preset**；换 preset 得到的数字不与主线直接比较。

## 4. 解码

- 默认**贪心**（`do_sample=False`）。MMAR 是 4 选 1，采样引入的方差没有信息量。
- `max_new_tokens=256`：答案通常是一个短语，256 足够；出现复读说明模型问题，不是预算问题。

## 4.5 冒烟结论（前 20 条）：选项字母会诱发"只回字母"

第一次跑 20 条时，`letter_text` 与 `text_only` 两套题面下模型都强烈倾向**只回字母**：

| preset | 只回字母 | 回原文 | 直接计分 |
|---|---|---|---|
| `letter_text`（要字母+原文） | 16/20 | 4/20 | 15.0% |
| `text_only`（只要原文） | 15/20 | 5/20 | — |

### 4.5.1 这不是"被训练成只答选项"，是选项的字母标签诱发的

20 条题 × 三组题面（`--preset` 之外的受控对照，全部用同一批题、同样要求输出原文）：

| 条件 | 仅回字母 | 字母+原文 | 仅回原文 |
|---|---|---|---|
| A 选项带字母 `(A) ...` | 12 | 8 | **0** |
| B 选项不带字母 `- ...` | 0 | 0 | **20** |
| C 完全不给选项 | 0 | 0 | **20** |

**结论：触发条件是选项的字母标签，不是任务类型。** 把 `(A)` 换成 `-` 后 20/20
直接输出原文；去掉选项后 20/20 自由作答（如 "Two men are arguing and then a gun is fired."）。
因此不能把"只回字母"当作模型的能力特征——它只在带字母的题面下出现。

推论：若改用无字母题面，可以省掉归一化这一步。是否切换取决于与 62.60% 的对照结果，
尚未执行。

### 4.5.2 归一化的作用与边界

直接计分 15% 是假象：官方 scorer 要求答案 token 出现在预测里，
回 `B` 的预测 cond1 必然失败，与答对答错无关。

因此加了一步确定性归一化（`eval/normalize.py`）：识别"输出就是单个选项字母"
（`B` / `(B)` / `B.` / `**B**` 等形态）时，替换成该选项的原文。

**为什么这不会虚高分数**（已实测验证）：

- 字母对 → 展开得到答案原文 → cond1/cond2 通过，该得的分照得；
- 字母错 → 展开得到的正是干扰项原文 → 其 token 属于 `incorrect_tokens`，
  cond2 判失败，该丢的分照丢；
- 归一化后文本准确率 **16/20**，字母准确率 **16/20**，两者完全相等。

原始输出保留在 `detail.jsonl` 的 `prediction_raw` 和 `predictions.json` 的
`model_prediction_raw` 里，可随时复核。

## 5. 与视觉侧的对应关系

| 视觉侧（jev-latent-loop） | 音频侧（本项目） |
|---|---|
| MMMU val 900 题，官方脚本计分 | MMAR 1000 题，官方脚本计分 |
| Qwen3-VL-2B，官方 54 | SALMONN-2-8B，模型卡 64.5 |
| 答案位置读字母 logits | 生成式（音频侧暂无 logits 读法） |
| 题面来自 `jev/prompts.py` | 题面来自 `eval/prompts.py` |

## 6. 已知坑

1. **`HF_ENDPOINT` 被设成 `hf-mirror.com`**，`huggingface_hub` 下载大文件会报
   "Distant resource does not seem to be on huggingface.co"。下载时显式覆盖：
   `HF_ENDPOINT=https://huggingface.co`。
2. **代理下载约 2.5 MB/s**，17.7 GB 权重约 2 h，3 GB 音频约 20 min。
3. **`/ssd/common/LLMs/SALMONN-2-8B` 读不了**（`srt22:srt22 700`，ACL 里连 group 都是空）。
   当前用的是 HF 上的 `marcoyang/SALMONN-2-8B` 同名公开仓。
4. **`fix_mistral_regex`** 在 transformers 4.57.6 不是显式参数，模型卡写法会透传报错，
   适配器里已做降级。
