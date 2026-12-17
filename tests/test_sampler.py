import pytest
import torch

from conftest import EOS_ID, MASK_ID, VOCAB
from dlmcw.sampler import block_attention_mask, generate
from dlmcw.watermark import score_tokens

KEY = b"sampler-key"


def run(model, prompt, **kw):
    settings = dict(mask_id=MASK_ID, eos_id=EOS_ID, gen_length=48, block_length=16, threshold=0.7)
    return generate(model, prompt, **{**settings, **kw})


def test_block_mask_is_block_causal():
    m = block_attention_mask(3, 2, torch.device("cpu"))[0, 0]
    assert m.shape == (6, 6)
    assert m[0, 1] == 1 and m[1, 2] == 0 and m[5, 0] == 1


def test_greedy_without_editing_fills_every_position(tiny_model, prompt):
    out = run(tiny_model, prompt, editing_threshold=None)
    assert MASK_ID not in out.tokens
    assert out.edits == []
    assert out.n_forward > 0
    assert out.tokens == run(tiny_model, prompt, editing_threshold=None).tokens


def test_editing_on_records_edits_that_match_the_output(tiny_model, prompt):
    out = run(tiny_model, prompt, editing_threshold=0.0)
    assert out.edits, "a random model changes its mind, so edits should occur"
    last = {}
    for e in out.edits:
        last[e.position] = e.new
    for pos, tok in last.items():
        if pos < len(out.tokens):
            assert out.tokens[pos] == tok


def test_editing_threshold_one_matches_editing_off(tiny_model, prompt):
    # No probability exceeds 1, so the reference loop with threshold 1.0 is editing off.
    off = run(tiny_model, prompt, editing_threshold=None)
    never = run(tiny_model, prompt, editing_threshold=1.0)
    assert off.tokens == never.tokens and never.edits == []


@pytest.mark.parametrize("editing_threshold", [None, 0.5])
def test_watermarked_generation_is_detected(tiny_model, prompt, editing_threshold):
    out = run(tiny_model, prompt, temperature=1.0, key=KEY, editing_threshold=editing_threshold, gen_length=96)
    assert out.tokens == run(tiny_model, prompt, temperature=1.0, key=KEY,
                             editing_threshold=editing_threshold, gen_length=96).tokens
    assert len(out.tokens) > 20
    assert score_tokens(out.tokens, KEY, VOCAB).p_value < 1e-4
    assert score_tokens(out.tokens, b"other-key", VOCAB).p_value > 1e-4


def test_key_and_temperature_must_agree(tiny_model, prompt):
    with pytest.raises(ValueError):
        run(tiny_model, prompt, temperature=1.0)
    with pytest.raises(ValueError):
        run(tiny_model, prompt, key=KEY)


def test_eos_stops_generation(tiny_model, prompt):
    def eos_model(x, attention_mask, position_ids):
        logits = tiny_model(x, attention_mask, position_ids)
        logits[..., EOS_ID] = 1e4
        return logits

    out = run(eos_model, prompt, editing_threshold=None)
    assert out.hit_eos and out.tokens == []
    assert out.n_forward == 1  # one confident pass fills the first block with EOS
