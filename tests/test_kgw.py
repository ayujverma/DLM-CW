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


# --- "prev" scheme (Gloaguen et al.) and watermark scope ---

from dlmcw.kgw import prev_bias, prev_green, prev_score, prev_seed  # noqa: E402


def test_prev_bias_is_the_gradient_of_the_expected_green_count():
    torch.manual_seed(0)
    vocab, n, mask, seed, delta = 12, 5, 11, prev_seed(KEY), 2.0
    logits = torch.randn(n, vocab)
    logits[:, mask] = -torch.inf
    block = torch.tensor([mask, 3, mask, mask, mask])  # slot 1 is committed
    G = prev_green(seed, torch.arange(vocab)[:, None], torch.arange(vocab)[None, :], vocab, 0.25).float()

    P = torch.softmax(logits, -1)
    P[1] = torch.nn.functional.one_hot(torch.tensor(3), vocab).float()
    P.requires_grad_(True)
    left = torch.cat([torch.nn.functional.one_hot(torch.tensor([7]), vocab).float(), P[:-1]])
    J = torch.einsum("th,hv,tv->", left, G, P)
    J.backward()

    bias = prev_bias(logits, block, 7, mask, seed, 0.25, delta, topk=vocab)
    masked = block == mask
    assert torch.allclose(bias[masked], (delta / 2) * P.grad[masked], atol=1e-6)


def test_prev_score_counts_each_pair_once():
    seed = prev_seed(KEY)
    pairs = [(a, b) for a in range(VOCAB) for b in range(VOCAB)]
    green = [p for p in pairs if prev_green(seed, torch.tensor(p[0]), torch.tensor(p[1]), VOCAB, 0.25)]
    a, b = green[0]
    det = prev_score([a, b, a, b, a, b], KEY, VOCAB, 0.25)  # pairs (a,b) and (b,a), each once
    assert det.n_tokens == 2 and det.score == 1 + int(prev_green(seed, torch.tensor(b), torch.tensor(a), VOCAB, 0.25))
    gen = torch.Generator().manual_seed(1)
    p = [prev_score(torch.randint(0, VOCAB, (60,), generator=gen).tolist(), f"k{i}".encode(), VOCAB, 0.25).p_value
         for i in range(300)]
    assert sum(x < 0.05 for x in p) / len(p) < 0.08


@pytest.mark.parametrize("scope,threshold", [("all", 0.7), ("fallback", 0.7), ("fallback", 1.0)])
def test_prev_scheme_generation_is_detected(tiny_model, prompt, scope, threshold):
    kw = dict(kgw_key=KEY, kgw_scheme="prev", watermark_scope=scope, threshold=threshold, editing_threshold=None)
    out = run(tiny_model, prompt, **kw)
    assert out.tokens == run(tiny_model, prompt, **kw).tokens and len(out.tokens) > 20
    assert prev_score(out.tokens, KEY, VOCAB, 0.25).p_value < 1e-3
    assert prev_score(out.tokens, b"other-key", VOCAB, 0.25).p_value > 1e-3


def test_scope_all_lets_the_bias_push_uncertain_green_tokens_over_the_threshold():
    """Slot 1 is 75/25 between tokens 1 and 2. With +2 on a green 2 and a red 1, the biased probability of 2
    is 0.71 > 0.7: scope "all" commits it on the first pass, scope "fallback" never writes it."""
    vocab, mask_id, eos_id = 8, 6, 7

    def model(x, attention_mask, position_ids):
        logits = torch.full((1, x.shape[1], vocab), -30.0)
        logits[0, 2, 0] = 0.0
        logits[0, 3, 1], logits[0, 3, 2] = torch.tensor([0.75, 0.25]).log()
        return logits

    seen = 0
    for i in range(200):
        key = f"k{i}".encode()
        green = green_lists(key, [1], vocab, 0.25)[0]
        kw = dict(mask_id=mask_id, eos_id=eos_id, gen_length=2, block_length=2, editing_threshold=None, kgw_key=key)
        everywhere = generate(model, torch.tensor([[3, 4]]), watermark_scope="all", **kw)
        fallback = generate(model, torch.tensor([[3, 4]]), watermark_scope="fallback", **kw)
        assert fallback.tokens == [0, 1]
        assert everywhere.tokens == [0, 2 if green[2] and not green[1] else 1]
        seen += bool(green[2] and not green[1])
    assert seen > 20
