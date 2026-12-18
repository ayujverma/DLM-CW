import math

import pytest
import torch

from conftest import EOS_ID, MASK_ID, VOCAB
from dlmcw.kgw import binomial_tail, green_lists, kgw_score
from dlmcw.sampler import generate
from dlmcw.watermark import position_uniforms

KEY = b"kgw-key"


def test_green_lists_are_keyed_per_position():
    g = green_lists(KEY, [0, 1, 2], 20000, 0.25)
    assert g.shape == (3, 20000) and g.dtype == torch.bool
    assert abs(g.float().mean().item() - 0.25) < 0.01
    assert torch.equal(g, green_lists(KEY, [0, 1, 2], 20000, 0.25))
    assert not torch.equal(g[0], g[1])
    assert not torch.equal(g, green_lists(b"other", [0, 1, 2], 20000, 0.25))
    assert not torch.equal(g[0], position_uniforms(KEY, 0, 20000) < 0.25)  # separate from the Gumbel PRF


def test_binomial_tail_is_exact():
    assert binomial_tail(10, 0, 0.25) == 1.0 and binomial_tail(10, 11, 0.25) == 0.0
    assert math.isclose(binomial_tail(10, 10, 0.25), 0.25**10, rel_tol=1e-9)
    brute = sum(math.comb(20, i) * 0.3**i * 0.7 ** (20 - i) for i in range(8, 21))
    assert math.isclose(binomial_tail(20, 8, 0.3), brute, rel_tol=1e-9)


def test_kgw_score_counts_green_tokens():
    g = green_lists(KEY, list(range(30)), VOCAB, 0.25)
    all_green = [int(row.nonzero()[0]) for row in g]
    det = kgw_score(all_green, KEY, VOCAB, 0.25)
    assert det.n_tokens == 30 and det.score == 30 and math.isclose(det.p_value, 0.25**30, rel_tol=1e-9)
    assert kgw_score([], KEY, VOCAB, 0.25).p_value == 1.0
    with pytest.raises(ValueError):
        kgw_score([VOCAB], KEY, VOCAB, 0.25)


def test_unwatermarked_text_is_rarely_flagged():
    gen = torch.Generator().manual_seed(0)
    p = [kgw_score(torch.randint(0, VOCAB, (50,), generator=gen).tolist(), f"k{i}".encode(), VOCAB, 0.25).p_value
         for i in range(400)]
    assert sum(x < 0.05 for x in p) / len(p) < 0.08  # the binomial test is conservative


def run(model, prompt, **kw):
    settings = dict(mask_id=MASK_ID, eos_id=EOS_ID, gen_length=96, block_length=16, threshold=0.7)
    return generate(model, prompt, **{**settings, **kw})


@pytest.mark.parametrize("editing_threshold", [None, 0.5])
def test_kgw_delta_zero_is_plain_greedy(tiny_model, prompt, editing_threshold):
    plain = run(tiny_model, prompt, editing_threshold=editing_threshold)
    zero = run(tiny_model, prompt, editing_threshold=editing_threshold, kgw_key=KEY, kgw_delta=0.0)
    assert plain.tokens == zero.tokens and plain.edits == zero.edits


@pytest.mark.parametrize("editing_threshold", [None, 0.5])
def test_kgw_generation_is_detected(tiny_model, prompt, editing_threshold):
    out = run(tiny_model, prompt, editing_threshold=editing_threshold, kgw_key=KEY)
    assert out.tokens == run(tiny_model, prompt, editing_threshold=editing_threshold, kgw_key=KEY).tokens
    assert len(out.tokens) > 20
    assert kgw_score(out.tokens, KEY, VOCAB, 0.25).p_value < 1e-4
    assert kgw_score(out.tokens, b"other-key", VOCAB, 0.25).p_value > 1e-4
    assert kgw_score(run(tiny_model, prompt, editing_threshold=editing_threshold).tokens, KEY, VOCAB,
                     0.25).p_value > 1e-4


def test_kgw_biases_only_fallback_commits():
    """Slot 0 is certain. Slot 1 is 75/25 (a threshold commit) or 60/40 (a fallback commit) between tokens 1, 2."""
    vocab, mask_id, eos_id, delta = 8, 6, 7, 2.0

    def model_for(q):
        def model(x, attention_mask, position_ids):
            logits = torch.full((1, x.shape[1], vocab), -30.0)
            logits[0, 2, 0] = 0.0
            logits[0, 3, 1], logits[0, 3, 2] = torch.tensor(q).log()
            return logits
        return model

    flipped = 0
    for i in range(200):
        key = f"k{i}".encode()
        kw = dict(mask_id=mask_id, eos_id=eos_id, gen_length=2, block_length=2, kgw_key=key, kgw_delta=delta)
        confident = generate(model_for([0.75, 0.25]), torch.tensor([[3, 4]]), editing_threshold=None, **kw)
        assert confident.tokens == [0, 1]  # greedy, whatever is green
        unsure = generate(model_for([0.6, 0.4]), torch.tensor([[3, 4]]), editing_threshold=None, **kw)
        green = green_lists(key, [1], vocab, 0.25)[0]
        expected = 2 if green[2] and not green[1] else 1  # 0.4 * e^2 beats 0.6, but not 0.6 * e^2
        assert unsure.tokens == [0, expected]
        flipped += expected == 2
        # Edits are the model's own greedy ones: token 1 has p 0.6 > 0.5, so a green 2 is edited back.
        edited = generate(model_for([0.6, 0.4]), torch.tensor([[3, 4]]), editing_threshold=0.5, **kw)
        assert edited.tokens == [0, 1]
        assert [(e.position, e.old, e.new) for e in edited.edits] == ([(1, 2, 1)] if expected == 2 else [])
    assert 20 < flipped < 60  # about 0.25 * 0.75 of keys


@pytest.mark.parametrize("bad", [dict(temperature=1.0, key=b"g"), dict(temperature=1.0, seed=0),
                                 dict(kgw_gamma=0.0), dict(kgw_delta=math.inf)])
def test_invalid_kgw_arguments_are_rejected(tiny_model, prompt, bad):
    with pytest.raises(ValueError):
        run(tiny_model, prompt, kgw_key=KEY, **bad)
