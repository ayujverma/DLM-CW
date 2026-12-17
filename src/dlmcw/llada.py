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
    def __init__(self, model_dir: str | Path = MODEL_ID, device: str = "auto", dtype: str = "auto"):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = resolve_device(device)
        self.dtype = resolve_dtype(dtype, self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
        # device_map loads weights straight onto the device; on a Mac this avoids a second 32 GB copy.
        self.model = AutoModelForCausalLM.from_pretrained(
            model_dir, trust_remote_code=True, dtype=self.dtype, device_map={"": str(self.device)}
        ).eval()
        self.mask_id = self.tokenizer.convert_tokens_to_ids("<|mask|>")
        self.eos_id = self.tokenizer.eos_token_id

    def __call__(self, x: torch.Tensor, attention_mask: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        # Same call as the model's own generate, including output_attentions=True, which selects the
        # same attention code path. The smoke test checks that our greedy output matches it token for token.
        mask = attention_mask.to(self.dtype)
        return self.model(x, attention_mask=mask, position_ids=position_ids, output_attentions=True).logits

    def encode_chat(self, user_message: str) -> torch.Tensor:
        ids = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": user_message}], add_generation_prompt=True, tokenize=True
        )
        if isinstance(ids, dict) or hasattr(ids, "input_ids"):
            ids = ids["input_ids"]
        return torch.tensor([ids], dtype=torch.long, device=self.device)

    def decode(self, tokens: list[int]) -> str:
        return self.tokenizer.decode(tokens, skip_special_tokens=True)

    def generate(self, user_message: str, *, editing: bool, **kwargs) -> Generation:
        """Generate an answer with the model card's quality settings; `editing=False` turns edits off."""
        settings = {**QUALITY, **kwargs}
        if not editing:
            settings["editing_threshold"] = None
        return generate(self, self.encode_chat(user_message), mask_id=self.mask_id, eos_id=self.eos_id, **settings)
