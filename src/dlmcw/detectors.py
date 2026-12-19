"""Detectors for keyed Gumbel watermarks (Stage A of the watermark-design plan), each with an exact null.

Under the null the text does not depend on the key. Then at every answer position the key's uniform at the
token is U(0, 1), so its score e_i = -log(1 - u_i(x_i)) is Exp(1), and for any model pass that reads the
text, x_i == argmax_v [log q_i(v) + G_i(v)] with probability q_i(x_i), independently across positions
(dlmcw.fixed_point).

  plain             sum e_i, Gamma(n, 1) under the null (dlmcw.watermark.score_tokens)
  entropy-weighted  sum w_i e_i, w_i the entropy of the model's q_i at the position, so near-certain tokens
                    count for little (Lu et al. 2024 weight the green-list score this way)
  match             sum of log 1 / q_i(x_i) over the positions where x_i == T(x)_i (dlmcw.fixed_point). A
                    text that matches everywhere gets the exact p-value prod q_i(x_i).
  oracle            knows each keyed token's probability p_i in the pass that wrote it (Generation.token_probs);
                    a keyed token is argmax(log p_i + G_i) by construction, so this is the match test on the
                    generator's own distributions: p-value prod p_i over the keyed tokens.
Simulated p-values are (1 + #{null >= observed}) / (1 + n), valid for any number of draws n.
"""

from __future__ import annotations

import math

import numpy as np

SIMULATIONS = 20000
_CHUNK = 2000


def _simulated_p(observed: float, draw, rng: np.random.Generator, n: int) -> float:
    """`draw(rng, k)` returns k null values of the statistic."""
    tol = 1e-9 * (1.0 + abs(observed))  # the observed sum may round differently from the simulated ones
    hits = sum(int((draw(rng, min(_CHUNK, n - lo)) >= observed - tol).sum()) for lo in range(0, n, _CHUNK))
    return (1 + hits) / (1 + n)


def entropy_weighted_p(weights, scores, rng: np.random.Generator, n: int = SIMULATIONS) -> float:
    """P(sum w_i E_i >= sum w_i e_i) with E_i ~ Exp(1) independent."""
    w = np.asarray(weights, dtype=float)
    if not len(w) or not w.any():
        return 1.0
    return _simulated_p(float(w @ np.asarray(scores, dtype=float)), lambda g, k: g.exponential(size=(k, len(w))) @ w, rng, n)


def match_p(q, matched, rng: np.random.Generator, n: int = SIMULATIONS) -> float:
    """P(sum m_i log(1 / q_i) >= observed) with m_i ~ Bernoulli(q_i) independent; exact when all match."""
    q, m = np.asarray(q, dtype=float), np.asarray(matched, dtype=bool)
    keep = q > 0  # a position whose token is not a candidate can never match
    q, m = q[keep], m[keep]
    if m.all():
        return float(np.exp(np.log(q).sum()))
    w = -np.log(q)
    return _simulated_p(float(w[m].sum()), lambda g, k: (g.random((k, len(q))) < q) @ w, rng, n)


def oracle_p(token_probs, token_keyed) -> float:
    p = np.asarray(token_probs, dtype=float)[np.asarray(token_keyed, dtype=bool)]
    return float(np.exp(np.log(p).sum()))


def fisher(p_values) -> float:
    """Combined p-value of independent p-values: P(chi-square with 2k dof >= -2 sum log p), in closed form."""
    half = -sum(math.log(p) for p in p_values)
    term = total = 1.0
    for j in range(1, len(p_values)):
        term *= half / j
        total += term
    return min(1.0, math.exp(-half) * total)
