"""Thin wrapper around inclusionAI/LLaDA2.1-mini (16B MoE, about 32 GB in bf16)."""

from __future__ import annotations

import time
from collections.abc import Iterator
from pathlib import Path

import torch

from dlmcw.device import resolve_device, resolve_dtype
from dlmcw.sampler import Decoder, Generation, generate, generate_batch

MODEL_ID = "inclusionAI/LLaDA2.1-mini"

# Decoding settings from the model card. "Quality" is threshold 0.7 with editing at 0.5.
QUALITY = {"threshold": 0.7, "editing_threshold": 0.5, "block_length": 32, "max_post_steps": 16}


class LLaDA21:
    """LLaDA2.1-mini with a block-causal attention mask.

    The model's own `generate` (Hugging Face snapshot 20e64e2) passes a 0/1 float mask, which transformers 5
    forwards unchanged and attention *adds* to its scores, so earlier blocks still see the current block.
    By default we pass a proper additive mask (0 where allowed, dtype min where blocked), as inclusionAI's
    TorchTurbo does. `hf_mask=True` reproduces the Hugging Face generate exactly, for comparison.
    """

    def __init__(self, model_dir: str | Path = MODEL_ID, device: str = "auto", dtype: str = "auto"):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = resolve_device(device)
        self.dtype = resolve_dtype(dtype, self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
        # device_map loads weights straight onto the device; on a Mac this avoids a second 32 GB copy.
        # use_kernels=False: on CUDA, transformers 5 otherwise swaps layers for kernels downloaded from the
        # Hub, which fails offline on compute nodes and would compute differently from the plain PyTorch on MPS.
        self.model = AutoModelForCausalLM.from_pretrained(
            model_dir, trust_remote_code=True, dtype=self.dtype, device_map={"": str(self.device)}, use_kernels=False
        ).eval()
        self.mask_id = self.tokenizer.convert_tokens_to_ids("<|mask|>")
        self.eos_id = self.tokenizer.eos_token_id

    def forward(
        self, x: torch.Tensor, attention_mask: torch.Tensor, position_ids: torch.Tensor, hf_mask: bool = False
    ) -> torch.Tensor:
        if hf_mask:
            mask = attention_mask.to(self.dtype)
        else:
            mask = torch.zeros(attention_mask.shape, dtype=self.dtype, device=attention_mask.device)
            mask.masked_fill_(attention_mask == 0, torch.finfo(self.dtype).min)
        return self.model(x, attention_mask=mask, position_ids=position_ids).logits

    def forward_rows(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        rows: torch.Tensor,
        hf_mask: bool = False,
    ) -> torch.Tensor:
        """Batched forward (`dlmcw.sampler.BatchModelFn`): logits only at `rows` (B, k) of each sequence.

        attention_mask (B, 1, L, L) holds 1 (attend), 0 (blocked by block causality) or -1 (padding).
        Padding is always blocked, so a padded row sees what it would see alone, `hf_mask` included. The
        head runs on the selected rows only: the model upcasts all logits to float32, and (B, L, vocab) of
        them would not fit. Its backbone ends in the final norm, so this equals `forward(...)` at `rows`.
        """
        min_value = torch.finfo(self.dtype).min
        if hf_mask:
            mask = attention_mask.clamp(min=0).to(self.dtype).masked_fill(attention_mask < 0, min_value)
        else:
            mask = torch.zeros(attention_mask.shape, dtype=self.dtype, device=attention_mask.device)
            mask.masked_fill_(attention_mask != 1, min_value)
        hidden = self.model.model(x, attention_mask=mask, position_ids=position_ids)[0]
        picked = hidden.gather(1, rows[..., None].expand(-1, -1, hidden.shape[-1]))
        return self.model.lm_head(picked).float()

    def encode_chat(self, user_message: str) -> torch.Tensor:
        ids = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": user_message}], add_generation_prompt=True, tokenize=True
        )
        if isinstance(ids, dict) or hasattr(ids, "input_ids"):
            ids = ids["input_ids"]
        return torch.tensor([ids], dtype=torch.long, device=self.device)

    def decode(self, tokens: list[int]) -> str:
        return self.tokenizer.decode(tokens, skip_special_tokens=True)

    def _settings(self, editing: bool, kwargs: dict) -> dict:
        settings = {**QUALITY, **kwargs, "mask_id": self.mask_id, "eos_id": self.eos_id}
        if not editing:
            settings["editing_threshold"] = None
        return settings

    def generate(self, user_message: str, *, editing: bool, hf_mask: bool = False, **kwargs) -> Generation:
        """Generate an answer with the model card's quality settings; `editing=False` turns edits off."""

        def model(x, attention_mask, position_ids):
            return self.forward(x, attention_mask, position_ids, hf_mask=hf_mask)

        return generate(model, self.encode_chat(user_message), **self._settings(editing, kwargs))

    def generate_many(
        self, requests: list[tuple[str, dict]], *, batch_size: int, hf_mask: bool = False
    ) -> Iterator[tuple[int, Generation, float]]:
        """Batched `generate` over (user_message, generate kwargs incl. `editing`) pairs.

        Yields (request index, Generation, seconds since that request joined the batch) as each finishes.
        """
        started: dict[int, float] = {}

        def decoders():
            for j, (message, kwargs) in enumerate(requests):
                kwargs = dict(kwargs)
                editing = kwargs.pop("editing")
                started[j] = time.time()
                yield Decoder(self.encode_chat(message), **self._settings(editing, kwargs))

        def model(x, attention_mask, position_ids, rows):
            return self.forward_rows(x, attention_mask, position_ids, rows, hf_mask=hf_mask)

        for j, gen in generate_batch(model, decoders(), batch_size):
            yield j, gen, time.time() - started[j]
