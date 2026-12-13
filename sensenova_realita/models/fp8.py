"""Run the single-5090 LightX2V weights with the native streaming pipeline."""

from __future__ import annotations

from pathlib import Path

import psutil
import torch
from accelerate import cpu_offload, init_empty_weights
from diffusers import AutoencoderKLMiniMaxH3
from safetensors import safe_open
from transformers import Qwen3VLConfig, Qwen3VLModel

from sensenova_realita.models.text_encoder import PromptEncoder, TextEncoderRoot
from sensenova_realita.models.transformer import CausalTransformer, sdpa
from sensenova_realita.models.vae import VAEHandler

VISION_SHARD = "text_encoder/model-00014-of-00014.safetensors"


class FP8Weights:
    """Lazy state dict for Accelerate. Only expand the active layer on CUDA."""

    def __init__(self, model, device, *paths, cache=False):
        self.device = device
        self.files = {}
        self.dtypes = {}
        self.cache = {}
        self.gpu_budget = self.cpu_budget = 0
        if cache:
            # Denoising visits the same 34 GB of weights several times per
            # chunk. Keep compressed tensors, reserving room for the KV
            # cache, activations, decoder, and other applications.
            free, _ = torch.cuda.mem_get_info(device)
            self.gpu_budget = max(0, min(free // 2, free - (12 << 30)))
            self.cpu_budget = psutil.virtual_memory().available // 2
        for path in paths:
            # Avoid reserving Windows pagefile space for a writable mapping
            # of the entire checkpoint. The OS can still cache repeated reads.
            source = safe_open(path, framework="pt", backend="pread")
            self.files.update(dict.fromkeys(source.keys(), source))
        for name, param in model.named_parameters():
            self.dtypes[name] = param.dtype
            if name not in self.files:
                raise ValueError(f"missing FP8 checkpoint parameter: {name}")
            weight = self.files[name].get_slice(name)
            if tuple(weight.get_shape()) != param.shape:
                raise ValueError(f"FP8 checkpoint shape mismatch: {name}")
            if weight.get_dtype() == "F8_E4M3":
                scale = name + "_scale"
                if scale not in self.files or self.files[scale].get_slice(
                    scale
                ).get_shape() != [param.shape[0], 1]:
                    raise ValueError(f"invalid or missing FP8 row scales: {name}")

    def _read(self, name):
        if name in self.cache:
            return self.cache[name].to(self.device)
        value = self.files[name].get_tensor(name)
        if value.nbytes <= self.gpu_budget:
            value = value.to(self.device)
            self.gpu_budget -= value.nbytes
            self.cache[name] = value
        elif value.nbytes <= self.cpu_budget:
            self.cpu_budget -= value.nbytes
            self.cache[name] = value
        return value.to(self.device)

    def __getitem__(self, name):
        value = self._read(name)
        dtype = self.dtypes[name]
        if value.dtype == torch.float8_e4m3fn:
            scales = self._read(name + "_scale")
            value = value.to(dtype).mul_(scales.to(dtype))
        return value.to(dtype)


def _offload(model, device, *paths, cache=False):
    model.requires_grad_(False).eval()
    weights = FP8Weights(model, device, *paths, cache=cache)
    return cpu_offload(model, execution_device=device, state_dict=weights)


def _empty_models(root):
    text_config = Qwen3VLConfig.from_pretrained(root / "text_encoder")
    text_config.text_config.num_hidden_layers = PromptEncoder.hidden_state_index
    with init_empty_weights():
        text = TextEncoderRoot(Qwen3VLModel(text_config))
        # The FP8 prefix ends at decoder layer 49. Realita consumes the
        # unnormalized state here, before the full model's final RMSNorm.
        text.model.language_model.norm = torch.nn.Identity()
        transformer = CausalTransformer.from_config(
            CausalTransformer.load_config(root / "transformer_realita")
        )
        video = AutoencoderKLMiniMaxH3.from_config(
            AutoencoderKLMiniMaxH3.load_config(root / "vae")
        )
    # Leave the generated rotary frequency buffers in float32.
    for model in (text, transformer):
        for parameter in model.parameters():
            parameter.data = parameter.data.bfloat16()
    return text, transformer, video


def load_components(root: Path, device: torch.device, *, tensorrt: bool):
    text, transformer, video = _empty_models(root)
    _offload(
        text, device, root / "realita_text_encoder_fp8.safetensors", root / VISION_SHARD
    )
    _offload(transformer, device, root / "realita_dit_fp8.safetensors", cache=True)
    _offload(video, device, root / "realita_video_vae_fp8.safetensors")
    attention = sdpa
    if tensorrt:
        from sensenova_realita.models.trt_attention import optional_attention

        attention = optional_attention(sdpa)
    for processor in transformer.attn_processors.values():
        processor.attention = attention
    prompt = PromptEncoder(str(root), torch.bfloat16, device, encoder=text)
    vae = VAEHandler(str(root), device, video_vae=video)
    return prompt, vae, transformer
