import math

import pytest
import torch

from dlmcw.watermark import (
    calibrate_threshold,
    edit_score_delta,
    gumbel_noise,
    position_uniforms,
    score_many,
    score_tokens,
)

KEY = b"test-key"


def test_prf_is_deterministic_and_key_dependent():
    a = position_uniforms(KEY, 7, 1000)
    assert torch.equal(a, position_uniforms(KEY, 7, 1000))
    assert not torch.equal(a, position_uniforms(KEY, 8, 1000))
    assert not torch.equal(a, position_uniforms(b"other", 7, 1000))
    assert 0 < a.min() and a.max() < 1


def test_gumbel_max_samples_the_model_distribution():
    # argmax(log p + G) over many independent positions should match p.
    probs = torch.tensor([0.5, 0.3, 0.15, 0.05])
    n = 20000
    noise = gumbel_noise(KEY, list(range(n)), 4)
    counts = torch.bincount((probs.log() + noise).argmax(-1), minlength=4).float()
    expected = probs * n
    chi2 = ((counts - expected) ** 2 / expected).sum().item()
    assert chi2 < 16.3  # 99.9th percentile of chi-square with 3 dof


def test_unwatermarked_text_has_uniform_p_values():
    gen = torch.Generator().manual_seed(0)
    p = [score_tokens(torch.randint(0, 50, (40,), generator=gen).tolist(), KEY, 50).p_value for _ in range(400)]
    frac_below = sum(x < 0.05 for x in p) / len(p)
    assert 0.02 < frac_below < 0.09


def test_watermarked_tokens_are_detected_only_with_their_key():
    vocab, n = 50, 60
    logits = torch.zeros(n, vocab)  # uniform model: maximal entropy
    tokens = (logits + gumbel_noise(KEY, list(range(n)), vocab)).argmax(-1).tolist()
    assert score_tokens(tokens, KEY, vocab).p_value < 1e-6
    assert score_tokens(tokens, b"wrong-key", vocab).p_value > 1e-3


def test_p_value_matches_gamma_tail():
    det = score_tokens([3, 1, 4, 1, 5], KEY, 10)
    # Gamma(n, 1) survival for integer n is a Poisson CDF: sum_{k<n} e^-S S^k / k!
    s = det.score
    expected = sum(math.exp(-s) * s**k / math.factorial(k) for k in range(5))
    assert det.p_value == pytest.approx(expected, rel=1e-9)
    assert score_tokens([], KEY, 10).p_value == 1.0


def test_calibrated_threshold_holds_fpr_on_new_texts():
    # 20,000 calibration sets of 100 null p-values, each tested on one fresh null p-value.
    gen = torch.Generator().manual_seed(1)
    cal = torch.rand(20000, 100, generator=gen, dtype=torch.float64)
    fresh = torch.rand(20000, generator=gen, dtype=torch.float64)
    thr = torch.tensor([calibrate_threshold(row.tolist(), fpr=0.01) for row in cal], dtype=torch.float64)
    fpr = (fresh < thr).double().mean().item()
    assert 0.008 < fpr < 0.012  # expected 1/101; the old floor(fpr * n) index gave 2/101
    with pytest.raises(ValueError):
        calibrate_threshold([0.5] * 50, fpr=0.01)
    with pytest.raises(ValueError):
        calibrate_threshold([0.5, float("nan")] * 100, fpr=0.01)


def test_score_many_matches_single_scoring_and_checks_inputs():
    texts = [[1, 2, 3], [4, 5, 6, 7, 8], []]
    assert score_many(texts, KEY, 10) == [score_tokens(t, KEY, 10) for t in texts]
    with pytest.raises(ValueError):
        score_tokens([1, -1], KEY, 10)  # -1 would silently index the last vocab entry
    with pytest.raises(ValueError):
        score_tokens([1, 10], KEY, 10)
    with pytest.raises(ValueError):
        score_tokens([1], b"", 10)


def test_edit_score_delta_is_the_change_in_score():
    before, after = [3, 1, 4, 1, 5], [3, 1, 9, 1, 5]
    delta = edit_score_delta(2, old=4, new=9, key=KEY, vocab_size=10)
    assert delta == pytest.approx(score_tokens(after, KEY, 10).score - score_tokens(before, KEY, 10).score)
