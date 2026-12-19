"""Keyed Gumbel-max watermark for diffusion LMs, keyed on (key, position) only.

Each generated position j gets a fixed vector of uniforms u_j = PRF(key, j) over the vocabulary.
Sampling picks argmax_v(log p(v) + G_j[v]) with Gumbel noise G_j = -log(-log u_j). For a single draw
this is an exact sample from p (up to float rounding). The noise depends only on the position, so the
sampler reuses it at every refinement step; the resulting process is not the same as native sampling,
which draws fresh noise each step.

Detection: each token contributes s_j = -log(1 - u_j[token_j]). If the tokens do not depend on the key,
the u's are independent Uniform(0,1), so S = sum s_j ~ Gamma(n, 1) and p = P(Gamma(n, 1) >= S).
That holds over the randomness of the key. For one fixed key, texts that share tokens at the same
positions share the same u's, so their p-values are correlated and the realised false positive rate
across texts can be far from nominal (on the tiny test model, 0% to 27% at a nominal 5%, depending on
the key). Calibrate per key on unwatermarked texts with `calibrate_threshold`, over several keys.
The PRF runs on the CPU, so the uniforms (and hence scores of given tokens) are identical on every
device. Generated tokens can still differ across devices because model numerics differ.
"""

from __future__ import annotations

import hashlib
import hmac
import math
from dataclasses import dataclass

import torch

_EPS = 1e-12


def position_uniforms(key: bytes, position: int, vocab_size: int) -> torch.Tensor:
    """Uniforms in (0, 1) for every vocab entry at one position, from HMAC-SHA256(key, position)."""
    if not key:
        raise ValueError("empty watermark key")
    if position < 0 or vocab_size <= 0:
        raise ValueError(f"need position >= 0 and vocab_size > 0, got {position}, {vocab_size}")
    digest = hmac.new(key, position.to_bytes(8, "big"), hashlib.sha256).digest()
    gen = torch.Generator(device="cpu").manual_seed(int.from_bytes(digest[:8], "big"))
    u = torch.rand(vocab_size, generator=gen, dtype=torch.float64, device="cpu")
    return u.clamp_(_EPS, 1.0 - _EPS)


def gumbel_noise(key: bytes, positions: list[int], vocab_size: int) -> torch.Tensor:
    """Gumbel noise of shape (len(positions), vocab_size), float32 on the CPU."""
    u = torch.stack([position_uniforms(key, p, vocab_size) for p in positions])
    return (-torch.log(-torch.log(u))).float()


@dataclass(frozen=True)
class Detection:
    n_tokens: int
    score: float  # Gumbel: S = sum of -log(1 - u). KGW (dlmcw.kgw): number of green tokens.
    p_value: float  # Gumbel: P(Gamma(n, 1) >= S). KGW: P(Binomial(n, gamma) >= greens). 1.0 if n = 0.


def score_many(texts: list[list[int]], key: bytes, vocab_size: int) -> list[Detection]:
    """Score many token lists with one key; texts[i][j] is the token at generated position j.

    Each position's uniforms are drawn once and shared across texts.
    """
    for tokens in texts:
        if any(not 0 <= t < vocab_size for t in tokens):
            raise ValueError("token id outside the vocabulary")
    scores = [0.0] * len(texts)
    for j in range(max(map(len, texts), default=0)):
        u = position_uniforms(key, j, vocab_size)
        for i, tokens in enumerate(texts):
            if j < len(tokens):
                scores[i] += -math.log1p(-u[tokens[j]].item())
    out = []
    for tokens, s in zip(texts, scores):
        n = len(tokens)
        if n == 0:
            out.append(Detection(0, 0.0, 1.0))
            continue
        out.append(Detection(n, s, gamma_p_value(n, s)))
    return out


def gamma_p_value(n: int, s: float) -> float:
    """P(Gamma(n, 1) >= s): the p-value of a sum of n scores."""
    return float(torch.special.gammaincc(torch.tensor(float(n), dtype=torch.float64), torch.tensor(s, dtype=torch.float64)))


def scores_and_noise(tokens: list[int], key: bytes, vocab_size: int) -> tuple[list[float], torch.Tensor]:
    """From one pass over the key's uniforms at generated positions 0 .. len(tokens) - 1: each token's score
    -log(1 - u_j(tokens[j])) (Exp(1) for a text that does not depend on the key), and `gumbel_noise` there."""
    scores, noise = [], []
    for j, t in enumerate(tokens):
        u = position_uniforms(key, j, vocab_size)
        scores.append(-math.log1p(-u[t].item()))
        noise.append(-torch.log(-torch.log(u)))
    return scores, torch.stack(noise).float() if noise else torch.zeros((0, vocab_size))


def score_tokens(tokens: list[int], key: bytes, vocab_size: int) -> Detection:
    """Score one generated token list."""
    return score_many([tokens], key, vocab_size)[0]


def edit_score_delta(position: int, old: int, new: int, key: bytes, vocab_size: int) -> float:
    """Change in S when the token at `position` goes from `old` to `new` (> 0 strengthens the watermark).

    Only meaningful for positions that end up in the scored text; EOS and length changes are separate.
    """
    u = position_uniforms(key, position, vocab_size)
    return math.log1p(-u[old].item()) - math.log1p(-u[new].item())


def calibrate_threshold(null_p_values: list[float], fpr: float = 0.01) -> float:
    """Empirical p-value threshold from unwatermarked texts scored with one key; flag a text when p < threshold.

    Uses the k-th smallest null p-value with k = floor(fpr * (n + 1)), so for continuous, exchangeable
    null p-values the expected false positive rate on a new text is k / (n + 1) <= fpr. (Using
    index floor(fpr * n) instead would give about 2% at n = 100.) Check the realised FPR on held-out texts.
    """
    if not 0 < fpr < 1:
        raise ValueError(f"fpr must be in (0, 1), got {fpr}")
    if any(not math.isfinite(p) or not 0 <= p <= 1 for p in null_p_values):
        raise ValueError("null p-values must be finite and in [0, 1]")
    n = len(null_p_values)
    k = math.floor(fpr * (n + 1))
    if k == 0:
        raise ValueError(f"need at least {math.ceil(1 / fpr) - 1} null texts for fpr={fpr}, got {n}")
    return sorted(null_p_values)[k - 1]
