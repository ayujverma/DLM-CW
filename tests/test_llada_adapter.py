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
    """Hugging Face-level fake: like LLaDA2.1's remote code, the 4D mask is added to attention scores as-is,
    and the model is a backbone (`.model`, ending in the final norm) followed by `.lm_head`."""

    def forward(self, x, attention_mask, position_ids):
        assert attention_mask.dtype == torch.float32  # cast to the model dtype
        return SimpleNamespace(logits=self.logits(x, attention_mask[0, 0], position_ids))

    @property
    def model(self):
        def backbone(x, attention_mask, position_ids):
            assert attention_mask.dtype == torch.float32 and attention_mask.ndim == 4
            self.last_backbone_mask = attention_mask
            return (self.hidden(x, attention_mask, position_ids),)

        return backbone

    def lm_head(self, hidden):
        return self.head_logits(hidden)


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


class MaskRecorder(FakeHFModel):
    def forward(self, x, attention_mask, position_ids):
        self.last_mask = attention_mask
        return super().forward(x, attention_mask, position_ids)


def test_hf_mask_lets_earlier_blocks_see_later_ones():
    # Same check as the smoke test's block-causal line, on the fake model.
    llada = make_adapter("cpu")
    n, b = 32, 16
    mask01 = torch.tril(torch.ones(2, 2)).repeat_interleave(b, 0).repeat_interleave(b, 1)[None, None]
    pos = torch.arange(n)[None]
    x = torch.randint(0, 40, (1, n))
    y = x.clone()
    y[:, b:] = 7  # change only the second block
    for hf_mask, leaks in [(False, False), (True, True)]:
        a = llada.forward(x, mask01, pos, hf_mask=hf_mask)[0, :b]
        c = llada.forward(y, mask01, pos, hf_mask=hf_mask)[0, :b]
        assert (not torch.allclose(a, c)) == leaks


def test_default_mask_is_additive_block_causal():
    llada = make_adapter("cpu")
    llada.model = MaskRecorder()
    mask01 = torch.tensor([[[[1.0, 0.0], [1.0, 1.0]]]])
    llada.forward(torch.zeros(1, 2, dtype=torch.long), mask01, torch.arange(2)[None])
    assert llada.model.last_mask[0, 0, 0, 1] == torch.finfo(torch.float32).min
    assert llada.model.last_mask[0, 0, 1].tolist() == [0.0, 0.0]
    llada.forward(torch.zeros(1, 2, dtype=torch.long), mask01, torch.arange(2)[None], hf_mask=True)
    assert torch.equal(llada.model.last_mask, mask01)  # Hugging Face generate passes 0/1 unchanged


def decisions(g):
    return g.tokens, g.hit_eos, g.n_forward, [(e.position, e.old, e.new, e.forward) for e in g.edits]


@pytest.mark.parametrize("hf_mask", [False, True])
def test_generate_many_matches_generate(hf_mask):
    llada = make_adapter("cpu")
    requests = [
        (message, dict(editing=editing, gen_length=40, **extra))
        for message in ("Hi", "What is 2 + 2? Show your work.", "Name a prime number below twenty, please.")
        for editing in (False, True)
        for extra in (dict(), dict(temperature=1.0, key=b"k"), dict(kgw_key=b"k", kgw_scheme="prev"))
    ]
    alone = [llada.generate(message, hf_mask=hf_mask, **kw) for message, kw in requests]
    got = {j: (gen, seconds) for j, gen, seconds in llada.generate_many(requests, batch_size=4, hf_mask=hf_mask)}
    assert sorted(got) == list(range(len(requests)))
    assert [decisions(got[j][0]) for j in range(len(requests))] == [decisions(g) for g in alone]
    assert all(seconds >= 0 for _, seconds in got.values())


def test_batched_mask_is_additive_and_blocks_padding():
    llada = make_adapter("cpu")
    min_value = torch.finfo(torch.float32).min
    mask = torch.tensor([[[[1, 0, -1], [1, 1, -1], [-1, -1, 1]]]], dtype=torch.int8)  # 2 real tokens, 1 padding
    x, pos, rows = torch.zeros(1, 3, dtype=torch.long), torch.tensor([[0, 1, 0]]), torch.tensor([[0, 1]])
    out = llada.forward_rows(x, mask, pos, rows)
    assert out.shape == (1, 2, VOCAB) and out.dtype == torch.float32
    seen = llada.model.last_backbone_mask[0, 0]
    assert seen.tolist() == [[0, min_value, min_value], [0, 0, min_value], [min_value, min_value, 0]]
    llada.forward_rows(x, mask, pos, rows, hf_mask=True)
    seen = llada.model.last_backbone_mask[0, 0]  # 0/1 as Hugging Face generate passes them, padding blocked
    assert seen.tolist() == [[1, 0, min_value], [1, 1, min_value], [min_value, min_value, 1]]


def test_loads_without_hub_kernels(monkeypatch):
    """transformers 5 fetches CUDA layer kernels from the Hub unless told not to; offline on TACC that crashes."""
    import transformers

    seen = {}

    class Tokenizer(FakeTokenizer):
        def convert_tokens_to_ids(self, token):
            return MASK_ID

    def load_model(*args, **kwargs):
        seen.update(kwargs)
        return FakeHFModel()

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: Tokenizer())
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", load_model)
    llada = LLaDA21("unused", device="cpu")
    assert seen["use_kernels"] is False
    assert (llada.mask_id, llada.eos_id) == (MASK_ID, EOS_ID)
