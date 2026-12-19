"""Stage A detectors and their exact nulls (dlmcw.detectors)."""

import math

import numpy as np
import pytest
import torch

from dlmcw.detectors import entropy_weighted_p, fisher, match_p, oracle_p
from dlmcw.watermark import gamma_p_value, gumbel_noise, score_tokens, scores_and_noise


def test_match_p_two_coin_flips():
    """q = (0.5, 0.5), one match: the null reaches log 2 unless both miss, so p = 0.75; both match: 0.25."""
    rng = np.random.default_rng(0)
    assert match_p([0.5, 0.5], [True, False], rng) == pytest.approx(0.75, abs=0.01)
    assert match_p([0.5, 0.5], [True, True], rng) == 0.25
    assert match_p([0.5, 0.5, 0.0], [True, True, False], rng) == 0.25  # a non-candidate token can never match
    assert match_p([0.5, 0.5], [False, False], rng) == pytest.approx(1.0, abs=1e-3)


def test_simulated_p_value_is_never_zero():
    """(1 + hits) / (1 + n): four matches at q = 0.01 are never reached in 1000 null draws."""
    assert match_p([0.01] * 5, [True, True, True, True, False], np.random.default_rng(0), n=1000) == 1 / 1001


def test_entropy_weighted_p_with_equal_weights_is_the_gamma_tail():
    """sum of n Exp(1) has P(S >= s) = exp(-s) sum_{j<n} s^j / j!."""
    rng = np.random.default_rng(1)
    scores = rng.exponential(size=6) + 0.8
    s = scores.sum()
    exact = math.exp(-s) * sum(s**j / math.factorial(j) for j in range(6))
    assert entropy_weighted_p(np.full(6, 2.5), scores, rng) == pytest.approx(exact, abs=0.01)
    assert entropy_weighted_p(np.zeros(6), scores, rng) == 1.0


@pytest.mark.parametrize("detector", ["match", "entropy"])
def test_simulated_p_values_hold_the_false_positive_rate(detector):
    """Texts that do not depend on the key: P(p <= alpha) <= alpha, and not far below it."""
    rng = np.random.default_rng(2)
    p = []
    for _ in range(1500):
        n = int(rng.integers(5, 60))
        if detector == "match":
            q = rng.beta(2.0, 1.0, size=n)
            p.append(match_p(q, rng.random(n) < q, rng, n=1000))
        else:
            p.append(entropy_weighted_p(rng.exponential(size=n), rng.exponential(size=n), rng, n=1000))
    p = np.array(p)
    for alpha in (0.05, 0.2):
        se = math.sqrt(alpha * (1 - alpha) / len(p))
        assert alpha - 5 * se <= (p <= alpha).mean() <= alpha + 3 * se


def test_oracle_p_multiplies_the_keyed_tokens_only():
    assert oracle_p([0.5, 0.2, 0.9], [1, 0, 1]) == pytest.approx(0.45)
    assert oracle_p([0.5], [0]) == 1.0


def test_fisher_combines_independent_p_values():
    assert fisher([0.3]) == pytest.approx(0.3)
    a, b = 0.04, 0.5
    assert fisher([a, b]) == pytest.approx(a * b * (1 - math.log(a * b)))
    rng = np.random.default_rng(3)
    combined = np.array([fisher(rng.random(5)) for _ in range(20000)])
    assert (combined <= 0.01).mean() == pytest.approx(0.01, abs=0.003)


def test_scores_and_noise_are_the_plain_score_and_the_samplers_noise():
    tokens = [5, 9, 9, 100, 3]
    scores, noise = scores_and_noise(tokens, b"k", 256)
    assert sum(scores) == pytest.approx(score_tokens(tokens, b"k", 256).score)
    assert gamma_p_value(len(tokens), sum(scores)) == pytest.approx(score_tokens(tokens, b"k", 256).p_value)
    assert torch.equal(noise, gumbel_noise(b"k", list(range(5)), 256))
