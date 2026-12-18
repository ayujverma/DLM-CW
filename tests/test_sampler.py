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


@pytest.mark.parametrize(
    "bad",
    [
        dict(temperature=1.0),  # stochastic needs a key or a seed
        dict(temperature=1.0, key=KEY, seed=0),  # not both
        dict(key=KEY),  # greedy takes neither
        dict(seed=0),
        dict(max_post_steps=-1),  # would return unresolved masks without a forward pass
        dict(block_length=0),
        dict(threshold=1.5),
        dict(editing_threshold=-0.1),
        dict(temperature=float("nan"), seed=0),
        dict(eos_id=MASK_ID),
    ],
)
def test_invalid_arguments_are_rejected(tiny_model, prompt, bad):
    with pytest.raises(ValueError):
        run(tiny_model, prompt, **bad)


def test_prompt_with_mask_token_is_rejected(tiny_model):
    with pytest.raises(ValueError):
        run(tiny_model, torch.tensor([[1, MASK_ID, 3]]))


def test_mask_token_is_never_proposed(tiny_model, prompt):
    def mask_loving_model(x, attention_mask, position_ids):
        logits = tiny_model(x, attention_mask, position_ids)
        logits[..., MASK_ID] = 1e4  # the model's favourite token is the mask
        return logits

    for kw in [dict(), dict(temperature=1.0, key=KEY), dict(temperature=1.0, seed=0)]:
        out = run(mask_loving_model, prompt, editing_threshold=0.0, **kw)
        assert MASK_ID not in out.tokens and (out.hit_eos or len(out.tokens) == 48)


def test_native_sampling_is_seeded_and_differs_from_keyed(tiny_model, prompt):
    a = run(tiny_model, prompt, temperature=1.0, seed=1, gen_length=96).tokens
    assert a == run(tiny_model, prompt, temperature=1.0, seed=1, gen_length=96).tokens
    assert a != run(tiny_model, prompt, temperature=1.0, seed=2, gen_length=96).tokens
    assert score_tokens(a, KEY, VOCAB).p_value > 1e-4  # not watermarked


def test_edit_records_are_consistent(tiny_model, prompt):
    out = run(tiny_model, prompt, temperature=1.0, key=KEY, editing_threshold=0.2, gen_length=96)
    assert out.edits
    for e in out.edits:
        assert e.old != e.new and MASK_ID not in (e.old, e.new)
        assert 0 <= e.old_probability <= 1 and 0.2 < e.new_probability <= 1
        assert 0 <= e.entropy <= torch.log(torch.tensor(float(VOCAB))) + 1e-4
    visible = out.visible_edits
    assert all(0 <= e.position < len(out.tokens) for e in visible)
    assert set(visible) <= set(out.edits)


def test_eos_stops_generation(tiny_model, prompt):
    def eos_model(x, attention_mask, position_ids):
        logits = tiny_model(x, attention_mask, position_ids)
        logits[..., EOS_ID] = 1e4
        return logits

    out = run(eos_model, prompt, editing_threshold=None)
    assert out.hit_eos and out.tokens == []
    assert out.n_forward == 1  # one confident pass fills the first block with EOS


def test_repeats_counts_immediate_repetitions():
    from dlmcw.sampler import Generation

    assert Generation([1, 2, 3, 4], False, 0).repeats == 0
    assert Generation([5, 5], False, 0).repeats == 1  # "TotalTotal"
    assert Generation([7, 8, 7, 8, 9], False, 0).repeats == 1  # "every morning every morning"
    assert Generation([3, 3, 3], False, 0).repeats == 2  # "= = ="
