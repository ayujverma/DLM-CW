"""Green-list (KGW) watermarks for diffusion LMs.

Kirchenbauer et al. (2023) add `delta` to the logits of a "green" fraction `gamma` of the vocabulary and
detect by counting green tokens. Autoregressive KGW picks the green list from the previous token, which a
diffusion LM may not have decided yet. Two schemes:
  * "position": the green list depends only on (key, position), with a PRF domain separate from the
    Gumbel watermark's (`dlmcw.watermark`). Detection is a binomial test on the green count.
  * "prev": Gloaguen et al. 2025 ("Watermarking Diffusion Language Models", arXiv 2509.24368; reference
    code github.com/eth-sri/diffusion-lm-watermark, their default config). The green list of a token
    depends on the previous token. Since that token may still be masked, each position's bias is the
    gradient of the expected green count J = sum_t sum_h sum_v P_{t-1}(h) P_t(v) G(h, v), restricted to
    the top-k tokens of each distribution: alpha_t(v) = E_{h ~ P_{t-1}}[G(h, v)] (the token is green
    given its likely left neighbours) + E_{w ~ P_{t+1}}[G(v, w)] (it makes its likely right neighbour
    green), scaled by delta / 2 (one fixed-point step, no KL constraint). Committed positions count as
    one-hot contexts. Detection is a binomial test over (previous, current) token pairs, each pair
    counted once. Differences from their code: our green-list hash is keyed by HMAC; we compute the
    expectations at temperature 1 (their default samples at 0.5); and a committed position's own bias,
    which only LLaDA 2.1's editor uses, comes from the model's distribution there rather than one-hot.
    The block's right neighbour outside the block is unknown and contributes nothing.

For one fixed key, texts that share tokens (at the same positions, or after the same token) get
correlated p-values; calibrate per key on unwatermarked texts.
"""

from __future__ import annotations

import hashlib
import hmac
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


# --- "prev" scheme (Gloaguen et al.) ---------------------------------------------------------------

_C1, _C2, _C3 = (c - (1 << 64) for c in (0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9, 0x94D049BB133111EB))
_MASK53 = (1 << 53) - 1
PREV_TOPK = 50


def prev_seed(key: bytes) -> int:
    if not key:
        raise ValueError("empty watermark key")
    return int.from_bytes(hmac.new(key, b"kgw-prev", hashlib.sha256).digest()[:7], "big")


def prev_green(seed: int, context: torch.Tensor, token: torch.Tensor, vocab_size: int, gamma: float) -> torch.Tensor:
    """G(context, token) as a bool tensor (broadcast shapes): a splitmix64 hash on the CPU, as in their code."""
    h, v = torch.broadcast_tensors(context.cpu().long(), token.cpu().long())
    z = h + v * vocab_size + seed + _C1
    z = (z ^ (z >> 30)) * _C2
    z = (z ^ (z >> 27)) * _C3
    z = z ^ (z >> 31)
    return ((z & _MASK53).double() / float(1 << 53)) < gamma


def prev_bias(logits: torch.Tensor, block: torch.Tensor, prev: int | None, mask_id: int, seed: int,
              gamma: float, delta: float, topk: int = PREV_TOPK) -> torch.Tensor:
    """Logit bias (len(block), vocab) for one block. `block` holds committed tokens or mask_id; `prev` is
    the token before the block (None at the very start)."""
    n, vocab = logits.shape
    k = min(topk, vocab)
    own = torch.softmax(logits.float(), dim=-1)
    committed = block != mask_id
    as_context = own.clone()  # a position seen as some neighbour's context: one-hot once committed
    as_context[committed] = 0.0
    as_context[committed, block[committed]] = 1.0
    first = torch.zeros(1, vocab, device=logits.device)
    if prev is not None:
        first[0, prev] = 1.0
    left = torch.cat([first, as_context[:-1]])  # P_{t-1}
    right = torch.cat([as_context[1:], torch.zeros(1, vocab, device=logits.device)])  # P_{t+1}
    own_p, own_i = own.topk(k, dim=-1)
    left_p, left_i = left.topk(k, dim=-1)
    right_p, right_i = right.topk(k, dim=-1)
    g_left = prev_green(seed, left_i[:, :, None], own_i[:, None, :], vocab, gamma).float()  # (n, h, v)
    g_right = prev_green(seed, own_i[:, :, None], right_i[:, None, :], vocab, gamma).float()  # (n, v, w)
    alpha = (left_p.cpu()[:, :, None] * g_left).sum(1) + (g_right * right_p.cpu()[:, None, :]).sum(-1)
    bias = torch.zeros(n, vocab, device=logits.device)
    bias.scatter_(1, own_i, (delta / 2) * alpha.to(logits.device))
    return bias


def prev_score(tokens: list[int], key: bytes, vocab_size: int, gamma: float) -> Detection:
    """Green count over (previous, current) pairs of a generated token list, each distinct pair once."""
    if not 0 < gamma < 1:
        raise ValueError(f"gamma must be in (0, 1), got {gamma}")
    if any(not 0 <= t < vocab_size for t in tokens):
        raise ValueError("token id outside the vocabulary")
    pairs = list(dict.fromkeys(zip(tokens[:-1], tokens[1:])))
    if not pairs:
        return Detection(0, 0.0, 1.0)
    h, v = torch.tensor(pairs).T
    greens = int(prev_green(prev_seed(key), h, v, vocab_size, gamma).sum())
    return Detection(len(pairs), float(greens), binomial_tail(len(pairs), greens, gamma))
