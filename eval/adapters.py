"""模型适配层：把"一段音频 + 一句题面"变成一次生成。

每个适配器只做三件事：加载、构造输入、生成。题面构造在 eval/prompts.py，
数据在 eval/mmar_data.py，计分在 eval/score_mmar.py——三者互不依赖。

新增一个模型 = 新写一个 Adapter 子类并在 ADAPTERS 里注册，不动其它文件。
"""

from __future__ import annotations

import abc
from typing import Any


class ModelAdapter(abc.ABC):
    """生成式音频模型的最小接口。"""

    name: str = "base"

    def __init__(self, model_path: str, device: str = "cuda", dtype: str = "bfloat16"):
        self.model_path = model_path
        self.device = device
        self.dtype = dtype
        self.model = None
        self.processor = None

    @abc.abstractmethod
    def load(self) -> None:
        """加载权重与 processor，常驻显存。"""

    @abc.abstractmethod
    def build_inputs(self, audio_path: str, instruction: str) -> dict[str, Any]:
        """构造一次前向的输入张量（不含 batch 维度以外的处理）。"""

    @abc.abstractmethod
    def decode(self, output_ids) -> str:
        """把生成的 token 解成文本。"""

    def generate(
        self,
        audio_path: str,
        instruction: str,
        *,
        max_new_tokens: int = 256,
        do_sample: bool = False,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int | None = None,
    ) -> str:
        """一次问答。默认贪心；采样参数仅在 do_sample=True 时下传。"""
        import torch

        inputs = self.build_inputs(audio_path, instruction)
        inputs = {k: v.to(self.device) for k, v in inputs.items() if hasattr(v, "to")}

        kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
        }
        if do_sample:
            kwargs.update(temperature=temperature, top_p=top_p)
            if top_k is not None:
                kwargs["top_k"] = top_k

        with torch.inference_mode():
            out = self.model.generate(**inputs, **kwargs)
        return self.decode(out[0])


class Salmonn2Adapter(ModelAdapter):
    """SALMONN-2（`marcoyang/SALMONN-2-8B`）：SPEAR 编码器 + Qwen3-8B。

    走 HF 原生路径（config 里带 auto_map，trust_remote_code 即可），
    不依赖 bytedance/SALMONN 仓库。

    processor 负责：加载并重采样音频、算 128-bin fbank、套 chat template、
    把 `<audio>` 换成模型内部标记。因此 instruction 里**不能**出现 `<audio>`。
    """

    name = "salmonn2"

    def load(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoProcessor

        dtype = getattr(torch, self.dtype)
        # 模型卡写法是 `fix_mistral_regex=False`，但该参数在新版 transformers 才显式支持；
        # 4.57.x 会把它透传给 tokenizer 并可能报错，因此不支持时退回普通调用。
        try:
            self.processor = AutoProcessor.from_pretrained(
                self.model_path, trust_remote_code=True, fix_mistral_regex=False
            )
        except (TypeError, ValueError):
            self.processor = AutoProcessor.from_pretrained(
                self.model_path, trust_remote_code=True
            )
        # transformers 5.x 默认用 meta tensor 惰性加载，SALMONN 的 Zipformer 自定义代码
        # 在 __init__ 里缓存位置编码、之后再 .to()，从 meta 张量搬不出来
        # （NotImplementedError: Cannot copy out of meta tensor）。
        # low_cpu_mem_usage=False 强制走实体化路径，代价是先落到 CPU 再上卡。
        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                trust_remote_code=True,
                dtype=dtype,
                low_cpu_mem_usage=False,
            )
            self.model = self.model.to(self.device)
        except TypeError:
            # 老版本 transformers 无此参数
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                trust_remote_code=True,
                dtype=dtype,
                device_map=self.device,
            )
        self.model = self.model.eval()
        # 注册时间戳 token（inject_temporal_embedding_nl=True 时必须）
        self.processor.prepare_model(self.model)

    @staticmethod
    def _load_wav(path: str):
        """用 scipy 读 wav -> (float32 单声道, 采样率)。

        不用 torchaudio.load：torchaudio 2.9 的 load 默认走 torchcodec 后端，
        本环境没装（也没装 soundfile）。processor 本身接受
        `{"array": ..., "sampling_rate": ...}`，所以这里自己读波形即可。
        MMAR 的 wav 是 48 kHz 立体声 16-bit PCM，重采样由 processor 负责。
        """
        import numpy as np
        from scipy.io import wavfile

        sr, data = wavfile.read(path)
        if data.dtype == np.int16:
            data = data.astype(np.float32) / 32768.0
        elif data.dtype == np.int32:
            data = data.astype(np.float32) / 2147483648.0
        else:
            data = data.astype(np.float32)
        if data.ndim == 2:
            data = data.mean(axis=1)
        return np.ascontiguousarray(data), int(sr)

    def build_inputs(self, audio_path: str, instruction: str) -> dict[str, Any]:
        wav, sr = self._load_wav(audio_path)
        return self.processor(
            audios=[{"array": wav, "sampling_rate": sr}], instruction=instruction
        )

    def decode(self, output_ids) -> str:
        return self.processor.decode(output_ids)

    def forward_logits(self, audio_path: str, instruction: str, label_ids: list[int],
                       use_cache: bool | None = None):
        """一次前向，返回最后一个有效位置在 label_ids 上的概率。

        与 generate 走同一条输入构造路径（processor 会套 chat template 并注入音频
        embedding），区别只是不做解码。SALMONN 的 forward 直接返回 base_llm 的
        CausalLMOutput，所以 `out.logits` 可用。

        注意：模型内部会在 `<|vision_start|>` 位置插入音频帧 embedding 和时间戳
        embedding，序列长度大于 `input_ids`。这里按 batch=1 处理（无右侧 padding），
        直接取 -1 即最后一位。
        """
        import torch

        from readout import readout_probs

        inputs = self.build_inputs(audio_path, instruction)
        inputs = {k: v.to(self.device) for k, v in inputs.items() if hasattr(v, "to")}

        with torch.inference_mode():
            kw = {} if use_cache is None else {"use_cache": use_cache}
            out = self.model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                audio_features=inputs["audio_features"],
                audio_lengths=inputs["audio_lengths"],
                audio_counts=inputs["audio_counts"],
                **kw,
            )
        return readout_probs(out.logits[0, -1, :], label_ids)

    def readout_with_hidden(self, audio_path: str, instruction: str, label_ids: list[int]):
        """一次前向同时取回读出概率与末位隐状态。

        隐状态用来回答一个和"换标签 token"等价的问题：模型的读出本身就是
        `logit = W[h]` 的四行，所以在同一批 h 上重新学一组线性权重，
        就等于"换一组标签行"。这样不必训练整个模型就能估出上限。
        """
        import torch
        from readout import readout_probs

        inputs = self.build_inputs(audio_path, instruction)
        inputs = {k: v.to(self.device) for k, v in inputs.items() if hasattr(v, "to")}
        with torch.inference_mode():
            out = self.model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                audio_features=inputs["audio_features"],
                audio_lengths=inputs["audio_lengths"],
                audio_counts=inputs["audio_counts"],
                output_hidden_states=True,
            )
        probs = readout_probs(out.logits[0, -1, :], label_ids)
        h = out.hidden_states[-1][0, -1, :].float().cpu().numpy()
        return probs, h

    def score_continuation(self, audio_path: str, instruction: str, continuation: str):
        """给"题面之后接着写 continuation"打对数似然分。

        返回 (sum_logprob, n_tokens)。不做生成，一次 teacher-forcing 前向：
        把 continuation 的 token 直接接在 assistant 轮开头，取它对应对数概率。

        位置从**序列末尾**倒数取，而不是用 `len(input_ids)` 推算——模型会在
        音频占位符处插入若干帧 embedding 和时间戳 embedding，扩增后的长度
        不等于 input_ids 的长度，但追加的 token 始终在末尾。
        """
        import torch

        tok = self.processor.tokenizer
        cont_ids = tok.encode(continuation, add_special_tokens=False)
        if not cont_ids:
            raise ValueError("continuation 编码为空")

        inputs = self.build_inputs(audio_path, instruction)
        ids = inputs["input_ids"]
        attn = inputs["attention_mask"]
        cont = torch.tensor([cont_ids], dtype=ids.dtype, device=ids.device)
        full_ids = torch.cat([ids, cont], dim=1)
        full_attn = torch.cat([attn, torch.ones_like(cont)], dim=1)

        inputs = {k: v.to(self.device) for k, v in inputs.items() if hasattr(v, "to")}
        with torch.inference_mode():
            out = self.model(
                input_ids=full_ids.to(self.device),
                attention_mask=full_attn.to(self.device),
                audio_features=inputs["audio_features"],
                audio_lengths=inputs["audio_lengths"],
                audio_counts=inputs["audio_counts"],
            )
        n = len(cont_ids)
        # 预测第 t 个续写 token 的是倒数第 n-t+1 行；整体取 logits[-(n+1):-1]
        rows = out.logits[0, -(n + 1):-1, :].float()
        lp = torch.log_softmax(rows, dim=-1)
        tgt = torch.tensor(cont_ids, device=lp.device).view(-1, 1)
        vals = lp.gather(1, tgt).squeeze(1)
        return float(vals.sum()), n


ADAPTERS: dict[str, type[ModelAdapter]] = {
    Salmonn2Adapter.name: Salmonn2Adapter,
}


def build_adapter(name: str, model_path: str, device: str, dtype: str) -> ModelAdapter:
    if name not in ADAPTERS:
        raise KeyError(f"未知模型适配器: {name}；可选 {sorted(ADAPTERS)}")
    adapter = ADAPTERS[name](model_path, device=device, dtype=dtype)
    adapter.load()
    return adapter
