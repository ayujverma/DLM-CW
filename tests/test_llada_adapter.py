"""The adapter's glue, checked with a fake model and tokenizer (the real model is the Mac smoke test)."""

from types import SimpleNamespace

import pytest
import torch

from conftest import EOS_ID, MASK_ID, VOCAB, TinyBlockModel
from dlmcw.llada import LLaDA21
from dlmcw.watermark import score_tokens


class FakeTokenizer:
    eos_token_id = EOS_ID

    def apply_chat_template(self, messages, add_generation_prompt, tokenize):
        return [1 + (ord(c) % 40) for c in messages[0]["content"]]

    def decode(self, tokens, skip_special_tokens):
        return " ".join(map(str, tokens))


class FakeHFModel(TinyBlockModel):
    def forward(self, x, attention_mask, position_ids, output_attentions):
        assert attention_mask.dtype == torch.float32  # cast to the model dtype
        return SimpleNamespace(logits=super().forward(x, attention_mask, position_ids))


def devices():
    out = ["cpu"]
    if torch.backends.mps.is_available():
        out.append("mps")
    if torch.cuda.is_available():
        out.append("cuda")
    return out


def make_adapter(device: str) -> LLaDA21:
    llada = object.__new__(LLaDA21)  # skip loading real weights
    llada.device, llada.dtype = torch.device(device), torch.float32
    llada.tokenizer, llada.model = FakeTokenizer(), FakeHFModel().to(device)
    llada.mask_id, llada.eos_id = MASK_ID, EOS_ID
    return llada


@pytest.mark.parametrize("device", devices())
def test_adapter_generates_with_and_without_editing(device):
    llada = make_adapter(device)
    off = llada.generate("What is 2 + 2?", editing=False, gen_length=48)
    on = llada.generate("What is 2 + 2?", editing=True, gen_length=48, editing_threshold=0.0)
    assert off.edits == [] and on.edits
    assert isinstance(llada.decode(off.tokens), str)


@pytest.mark.parametrize("device", devices())
def test_watermark_survives_device_choice(device):
    llada = make_adapter(device)
    out = llada.generate("Name a prime.", editing=True, gen_length=96, temperature=1.0, key=b"k")
    assert score_tokens(out.tokens, b"k", VOCAB).p_value < 1e-4
