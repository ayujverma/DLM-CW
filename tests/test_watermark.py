import math

import pytest
import torch

from dlmcw.watermark import calibrate_threshold, gumbel_noise, position_uniforms, score_tokens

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


def test_calibrated_threshold_bounds_false_positives():
    null = [i / 1000 for i in range(1, 1001)]
    thr = calibrate_threshold(null, fpr=0.01)
    assert sum(p < thr for p in null) <= 10
    with pytest.raises(ValueError):
        calibrate_threshold(null[:50], fpr=0.01)
