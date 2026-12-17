"""Keyed Gumbel-max watermark for diffusion LMs, keyed on (key, position) only.

Each generated position j gets a fixed vector of uniforms u_j = PRF(key, j) over the vocabulary.
Sampling picks argmax_v(log p(v) + G_j[v]) with Gumbel noise G_j = -log(-log u_j), an exact sample
from p. Because the noise depends only on the position, not on neighbouring tokens, it is the
same at every refinement step, which suits a model that fills and edits positions out of order.

Detection: each token contributes s_j = -log(1 - u_j[token_j]). Without the watermark the u's
are independent Uniform(0,1), so S = sum s_j ~ Gamma(n, 1) and p = P(Gamma(n, 1) >= S).
The PRF runs on the CPU, so samples and scores are identical on cuda, mps and cpu.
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
    if position < 0:
        raise ValueError(f"position must be >= 0, got {position}")
    digest = hmac.new(key, position.to_bytes(8, "big"), hashlib.sha256).digest()
    gen = torch.Generator(device="cpu").manual_seed(int.from_bytes(digest[:8], "big"))
    u = torch.rand(vocab_size, generator=gen, dtype=torch.float64)
    return u.clamp_(_EPS, 1.0 - _EPS)


def gumbel_noise(key: bytes, positions: list[int], vocab_size: int) -> torch.Tensor:
    """Gumbel noise of shape (len(positions), vocab_size), float32 on the CPU."""
    u = torch.stack([position_uniforms(key, p, vocab_size) for p in positions])
    return (-torch.log(-torch.log(u))).float()


@dataclass(frozen=True)
class Detection:
    n_tokens: int
    score: float  # S = sum of -log(1 - u)
    p_value: float  # P(Gamma(n, 1) >= S); 1.0 when there are no tokens


def score_tokens(tokens: list[int], key: bytes, vocab_size: int) -> Detection:
    """Score generated tokens; tokens[j] is the token at generated position j."""
    s = 0.0
    for j, tok in enumerate(tokens):
        u = position_uniforms(key, j, vocab_size)[tok].item()
        s += -math.log1p(-u)
    n = len(tokens)
    if n == 0:
        return Detection(0, 0.0, 1.0)
    p = torch.special.gammaincc(torch.tensor(float(n), dtype=torch.float64), torch.tensor(s, dtype=torch.float64))
    return Detection(n, s, float(p))


def calibrate_threshold(null_p_values: list[float], fpr: float = 0.01) -> float:
    """Empirical p-value threshold from unwatermarked texts scored with one key.

    Flag a text when p < threshold. At most floor(fpr * N) of the null texts are flagged.
    """
    n = len(null_p_values)
    if n < math.ceil(1 / fpr):
        raise ValueError(f"need at least {math.ceil(1 / fpr)} null texts for fpr={fpr}, got {n}")
    ordered = sorted(null_p_values)
    return ordered[math.floor(fpr * n)]
