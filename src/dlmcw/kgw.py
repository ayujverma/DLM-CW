"""Green-list (KGW) watermark for diffusion LMs, keyed on (key, position) only.

Kirchenbauer et al. (2023) add `delta` to the logits of a "green" fraction `gamma` of the vocabulary and
detect by counting green tokens. Autoregressive KGW picks the green list from the previous token; a
diffusion LM fills positions out of order, so here the list depends only on the position, like the
Gumbel watermark in `dlmcw.watermark` (with a separate PRF domain). LLaDA's own decoding, greedy or not,
runs unchanged on the biased logits, so commits and edits both see the watermark.

Detection: if the tokens do not depend on the key, each is green with probability gamma, so the green
count is Binomial(n, gamma) and p = P(X >= greens). As with the Gumbel detector, for one fixed key texts
that share tokens at the same positions get correlated p-values; calibrate per key on unwatermarked texts.
"""

from __future__ import annotations

import math

import torch

from dlmcw.watermark import Detection, position_uniforms


def _green_uniforms(key: bytes, position: int, vocab_size: int) -> torch.Tensor:
    if not key:
        raise ValueError("empty watermark key")
    return position_uniforms(b"kgw:" + key, position, vocab_size)


def green_lists(key: bytes, positions: list[int], vocab_size: int, gamma: float) -> torch.Tensor:
    """Bool tensor (len(positions), vocab_size), True where a token is green at that position (CPU)."""
    if not 0 < gamma < 1:
        raise ValueError(f"gamma must be in (0, 1), got {gamma}")
    return torch.stack([_green_uniforms(key, p, vocab_size) < gamma for p in positions])


def kgw_score(tokens: list[int], key: bytes, vocab_size: int, gamma: float) -> Detection:
    """Green count of a generated token list (tokens[j] at generated position j) and its binomial p-value."""
    if not 0 < gamma < 1:
        raise ValueError(f"gamma must be in (0, 1), got {gamma}")
    if any(not 0 <= t < vocab_size for t in tokens):
        raise ValueError("token id outside the vocabulary")
    greens = sum(bool(_green_uniforms(key, j, vocab_size)[t] < gamma) for j, t in enumerate(tokens))
    return Detection(len(tokens), float(greens), binomial_tail(len(tokens), greens, gamma))


def binomial_tail(n: int, k: int, p: float) -> float:
    """P(X >= k) for X ~ Binomial(n, p), summed exactly in log space."""
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    logs = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * math.log(p)
            + (n - i) * math.log1p(-p) for i in range(k, n + 1)]
    top = max(logs)
    return min(1.0, math.exp(top) * sum(math.exp(x - top) for x in logs))
