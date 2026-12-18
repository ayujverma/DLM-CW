"""Thin wrapper around inclusionAI/LLaDA2.1-mini (16B MoE, about 32 GB in bf16)."""

from __future__ import annotations

from pathlib import Path

import torch

from dlmcw.device import resolve_device, resolve_dtype
from dlmcw.sampler import Generation, generate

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

    def encode_chat(self, user_message: str) -> torch.Tensor:
        ids = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": user_message}], add_generation_prompt=True, tokenize=True
        )
        if isinstance(ids, dict) or hasattr(ids, "input_ids"):
            ids = ids["input_ids"]
        return torch.tensor([ids], dtype=torch.long, device=self.device)

    def decode(self, tokens: list[int]) -> str:
        return self.tokenizer.decode(tokens, skip_special_tokens=True)

    def generate(self, user_message: str, *, editing: bool, hf_mask: bool = False, **kwargs) -> Generation:
        """Generate an answer with the model card's quality settings; `editing=False` turns edits off."""
        settings = {**QUALITY, **kwargs}
        if not editing:
            settings["editing_threshold"] = None

        def model(x, attention_mask, position_ids):
            return self.forward(x, attention_mask, position_ids, hf_mask=hf_mask)

        return generate(model, self.encode_chat(user_message), mask_id=self.mask_id, eos_id=self.eos_id, **settings)
