from __future__ import annotations

from typing import Any

import torch
from transformers import (
    Qwen2TokenizerFast,
    Qwen3VLForConditionalGeneration,
    Qwen3VLProcessor,
)

from sensenova_realita.packing import build_image_presentation


class TextEncoderRoot(torch.nn.Module):
    """Qwen3-VL base model exposed as the actual FSDP forward root."""

    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def get_fsdp_wrap_module_list(self):
        visual_blocks = getattr(getattr(self.model, "visual", None), "blocks", ())
        return list(visual_blocks) + list(self.model.language_model.layers)

    def forward(self, *, hidden_state_index: int = 50, **kwargs) -> torch.Tensor:
        """Return one Qwen hidden state while still running the complete model."""
        layers = self.model.language_model.layers
        if not 1 <= hidden_state_index <= len(layers):
            raise ValueError(
                f"MiniMax-H3 requires Qwen3-VL hidden_states[{hidden_state_index}], "
                f"but only {len(layers) + 1} states are available"
            )
        kwargs["output_hidden_states"] = False
        kwargs["return_dict"] = True

        # Transformers replaces the last recorded decoder output with the final
        # normalized state. Earlier entries are decoder outputs, before the
        # optional DeepStack visual residual added by the language-model loop.
        if hidden_state_index == len(layers):
            return self.model(**kwargs).last_hidden_state

        captured = None

        def capture_hidden_state(module, args, output):
            nonlocal captured
            captured = output[0] if isinstance(output, tuple) else output

        handle = layers[hidden_state_index - 1].register_forward_hook(
            capture_hidden_state
        )
        try:
            self.model(**kwargs)
        finally:
            handle.remove()
        if not torch.is_tensor(captured):
            raise RuntimeError(
                f"Qwen3-VL did not produce hidden_states[{hidden_state_index}]"
            )
        return captured


class PromptEncoder:
    hidden_state_index = 50

    def __init__(
        self,
        repo_path: str,
        dtype: torch.dtype,
        device: torch.device,
        *,
        revision: str | None = None,
        encoder: TextEncoderRoot | None = None,
    ):
        self.dtype = dtype
        self.device = device
        self.tokenizer = Qwen2TokenizerFast.from_pretrained(
            repo_path, subfolder="tokenizer", revision=revision
        )
        # Select the tokenizer declared by the H3 processor assets.
        self.processor = Qwen3VLProcessor.from_pretrained(
            repo_path, subfolder="processor", revision=revision, tokenizer_type="qwen2"
        )
        if encoder is None:
            checkpoint = Qwen3VLForConditionalGeneration.from_pretrained(
                repo_path,
                subfolder="text_encoder",
                torch_dtype=dtype,
                revision=revision,
            )
            encoder = TextEncoderRoot(checkpoint.model)
        self.encoder = encoder
        self.encoder.requires_grad_(False).eval()

    @torch.no_grad()
    def encode_text(self, prompt: str) -> tuple[torch.Tensor, torch.Tensor]:
        token_ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        return self._forward(token_ids, [1] * len(token_ids))

    @torch.no_grad()
    def encode_reference_prompt(
        self,
        prompt: str,
        reference_images: list[Any],
        num_audio_references: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        vision = self.processor.image_processor(
            images=reference_images, return_tensors="pt"
        )
        pixel_values = vision["pixel_values"]
        image_grid_thw = vision["image_grid_thw"]
        merge_size = self.processor.image_processor.merge_size**2
        image_token_counts = [int(grid.prod()) // merge_size for grid in image_grid_thw]
        token_ids, token_tags = build_image_presentation(
            self.tokenizer,
            prompt,
            image_token_counts,
            num_audio_references,
        )
        return self._forward(
            token_ids,
            token_tags,
            pixel_values=pixel_values.to(self.device, dtype=self.dtype),
            image_grid_thw=image_grid_thw.to(self.device),
        )

    def _forward(
        self,
        token_ids: list[int],
        token_tags: list[int],
        *,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        input_ids = torch.tensor([token_ids], dtype=torch.long, device=self.device)
        mm_token_type_ids = torch.tensor(
            self.processor.create_mm_token_type_ids([token_ids]),
            dtype=torch.long,
            device=self.device,
        )
        embeds = self.encoder(
            hidden_state_index=self.hidden_state_index,
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            mm_token_type_ids=mm_token_type_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            use_cache=False,
        )
        embeds = embeds.to(self.dtype)
        tags = torch.tensor(token_tags, dtype=torch.long, device=embeds.device)
        return embeds, tags
