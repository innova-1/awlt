# 环境

> 记**实测可跑**的那一套，不是上游声明的。版本号取自
> `/ssd/yanjc/anaconda3/envs/awlt`，`requirements.txt` 与本文一一对应。

## 1. 硬件与系统

| 项 | 值 |
|---|---|
| GPU | 8 × NVIDIA RTX 4090（24 GB，无 NVLink） |
| 驱动 | 565.57.01 |
| 本项目占用 | 单卡即可（8B 权重 bf16 约 17 GB，留 4–6 GB 余量） |
| 主机 | Linux 6.5 |

显存实测：SALMONN-2-8B 加载后约 17.5 GB / 24564 MiB，单卡跑得下，
不需要 `device_map="auto"` 做多卡切分。

## 2. 软件

| 项 | 值 |
|---|---|
| Python | 3.11.18 |
| CUDA（torch 自带） | 12.8 |
| torch / torchaudio | 2.9.0+cu128 |
| transformers | 4.57.6 |
| huggingface-hub | 0.36.2 |
| numpy / scipy | 2.2.6 / 1.17.1 |
| fastapi / uvicorn | 0.165.0 / 0.54.0 |

完整清单见 [`requirements.txt`](../requirements.txt)。

## 3. 安装

```bash
conda create -n awlt python=3.11 -y
conda activate awlt
pip install torch==2.9.0 torchaudio==2.9.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

## 4. 版本约束（换版本前必读）

| 约束 | 原因 | 违反后的症状 |
|---|---|---|
| `transformers >= 4.57, < 5` | SALMONN-2 的 custom code 依赖 Qwen3 tokenizer 配置；5.x 改了 `ProcessorMixin` 接口 | `AutoProcessor.from_pretrained` 报 KeyError / 接口不存在 |
| `torch >= 2.0`，`torchaudio` 与 `torch` 同版本 | 混版本会触发 ABI 不匹配 | `torchaudio` import 失败或 `fbank` 结果异常 |
| **不要为了"补全"去装 torchcodec** | torchaudio 2.9 的 `load` 默认调它；本项目改用 scipy 读 wav，全程不碰 | 装了通常无害，但会让人误以为读音频的路径是 `torchaudio.load`，从而改坏代码 |
| **不要装 gradio** | demo 用 fastapi 实现；gradio 会连带升降 fastapi/pydantic | 现有环境可能直接起不来 |

## 5. 网络

| 项 | 值 |
|---|---|
| HTTP/HTTPS 代理 | `http://10.0.0.204:1080` |
| 实测带宽 | 约 2.5 MB/s（17 GB 权重约 2 h） |
| `HF_ENDPOINT` | 环境里被设成 `https://hf-mirror.com` |

**下载大文件时必须显式覆盖 `HF_ENDPOINT`**，否则 `huggingface_hub` 会报
"Distant resource does not seem to be on huggingface.co"：

```bash
HF_ENDPOINT=https://huggingface.co python -m huggingface_hub.cli.hf download <repo> --local-dir <dir>
```

## 6. 数据与权重的落盘位置

| 项 | 路径 | 大小 |
|---|---|---|
| MMAR meta | `/ssd/yanjc/Data/audio/mmar/meta/MMAR-meta.json` | 0.7 MB |
| MMAR 官方计分脚本 | `/ssd/yanjc/Data/audio/mmar/meta/evaluation.py` | 4.5 KB |
| MMAR 音频 | `/ssd/yanjc/Data/audio/mmar/extract/audio/*.wav` | 3.5 GB / 1000 个 |
| SALMONN-2-8B 权重 | `/ssd/yanjc/models/SALMONN-2-8B` | 17 GB |
| 评测结果 | `/ssd/yanjc/results/mmar/` | — |
| 日志 | `/ssd/yanjc/log/awlt/` | — |

均**不入库**，仓库只含 `docs/`、`demo/`、`eval/` 和 `README.md`。

## 7. 取权重的两条路

```bash
# 路径 A：HF 公开仓（当前在用）
HF_ENDPOINT=https://huggingface.co \
  python -m huggingface_hub.cli.hf download marcoyang/SALMONN-2-8B \
  --local-dir /ssd/yanjc/models/SALMONN-2-8B

# 路径 B：共享目录 /ssd/common/LLMs/SALMONN-2-8B
#   注意权限是 srt22:srt22 700，其他账号读不了，需要 owner 执行 chmod o+rX
```

## 8. 自检

```bash
PY=/ssd/yanjc/anaconda3/envs/awlt/bin/python

$PY - <<'EOF'
import torch, torchaudio, transformers, scipy
from torchaudio.compliance.kaldi import fbank
print("torch", torch.__version__, "cuda", torch.version.cuda)
print("torchaudio", torchaudio.__version__)
print("transformers", transformers.__version__)
print("cuda_available", torch.cuda.is_available())
EOF

# 端到端 20 条冒烟（约 2 分钟，含模型加载）
CUDA_VISIBLE_DEVICES=1 $PY eval/gen_mmar.py \
  --model-path /ssd/yanjc/models/SALMONN-2-8B \
  --out /ssd/yanjc/results/mmar/smoke --limit 20
```

## 9. 已知的环境坑

| 坑 | 症状 | 处置 |
|---|---|---|
| torchcodec 缺失 | `ImportError: TorchCodec is required for load_with_torchcodec` | 用 `scipy.io.wavfile` 读 wav，传 `{"array","sampling_rate"}` 给 processor |
| `HF_ENDPOINT` 指向镜像 | `LocalEntryNotFoundError` / "Distant resource does not seem to be on huggingface.co" | 下载命令前加 `HF_ENDPOINT=https://huggingface.co` |
| VS Code askpass socket 失效 | `git push` 报 `ECONNREFUSED /run/user/*/vscode-git-*.sock` | 重开 VS Code 窗口，或 `GIT_ASKPASS=` 后用 PAT |
| `fix_mistral_regex` | transformers 4.57.6 不认该参数 | 适配器里已 try/except 降级 |
