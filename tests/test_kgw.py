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


@pytest.mark.parametrize("bad", [dict(temperature=1.0, key=b"g"), dict(kgw_gamma=0.0), dict(kgw_delta=math.inf)])
def test_invalid_kgw_arguments_are_rejected(tiny_model, prompt, bad):
    with pytest.raises(ValueError):
        run(tiny_model, prompt, kgw_key=KEY, **bad)
