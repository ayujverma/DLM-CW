"""Capacity audit for a keyed fixed-point watermark on LLaDA 2.1: how much detection the method could reach,
predicted from unwatermarked answers before the watermark is built (the go/no-go test of the project's
watermark-design doc).

The method: after decoding and editing, a polishing pass moves the text to a fixed point x = T(x), with
T(x)_i = argmax_v [log q~_i(v | x) + G_i(v)]. q_i(. | x) is the model's distribution at answer position i in a
forward pass over the finished text: with every token visible (the edit head, pass "k1") or with every
second answer position masked (two forward passes, pass "k2"). q~_i is q_i over the tokens with
q_i(v) >= min_prob, at temperature tau. With a gate, positions where max_v q_i(v | x) > gate are set to the
top token and carry no evidence. G_i is keyed Gumbel noise. The detector recomputes q~ from the text and
checks m_i = [x_i == T(x)_i]. For a text that does not depend on the key, the m_i are independent
Bernoulli(q~_i(x_i)), so

    Lambda = sum_i m_i log((1 - eta) / q~_i(x_i)) + (1 - m_i) log(eta / (1 - q~_i(x_i)))

has E[exp(Lambda)] = 1: it is a log e-value, and e-values multiply across answers.

Predictions, per answer and for 3 answers pooled (their Lambdas summed):
  * A watermarked answer is modelled as a perfect fixed point drawn position by position from q~ of the
    native answer (all m_i = 1). This assumes polishing converges and ignores how a changed token moves its
    neighbours' q.
  * "any text": flag when Lambda >= log(1 / alpha). The false-positive rate is at most alpha for every text
    that does not depend on the key, with no calibration set.
  * "native null": flag when Lambda is above the 1 - alpha quantile of Lambda on the unwatermarked native
    answers themselves, over random keys. TIDEmark sets its thresholds this way (on unwatermarked texts);
    the false-positive rate then holds for texts like those answers only.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import torch

from dlmcw.sampler import block_attention_mask

STORE_MIN_PROB = 1e-4  # candidates stored per position; a summary can raise the floor (min_prob)
MAX_CANDIDATES = 64
# Batched forward (`dlmcw.sampler.BatchModelFn`): logits at `rows` (B, k) of each sequence.
RowsFn = Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


def full_sequence(prompt_ids: torch.Tensor, tokens: list[int], hit_eos: bool, eos_id: int, block_length: int) -> torch.Tensor:
    """Prompt and answer as the decoder left them: EOS from the answer's end to the end of its block."""
    n_prompt = prompt_ids.shape[1]
    n = n_prompt + len(tokens)
    x = torch.full((-(-(n + int(hit_eos)) // block_length) * block_length,), eos_id, dtype=torch.long)
    x[:n_prompt] = prompt_ids[0].cpu()
    x[n_prompt:n] = torch.tensor(tokens, dtype=torch.long)
    return x.to(prompt_ids.device)


@torch.no_grad()
def position_stats(logits: torch.Tensor, tokens: torch.Tensor, mask_id: int, chunk: int = 256) -> tuple[float, list]:
    """Summed full-vocabulary entropy (bits) of the rows of `logits` (one per answer position, `tokens` the
    answer's tokens there), and the spots: [row, index of the token among the candidates or -1, candidate
    probabilities largest first] for every row with a second candidate (probability >= STORE_MIN_PROB) or whose
    token is not the top one. Rows with neither are forced: the top token, nothing to choose."""
    entropy, spots = 0.0, []
    mask = torch.tensor([mask_id], device=logits.device)
    for lo in range(0, len(logits), chunk):
        logp = torch.log_softmax(logits[lo : lo + chunk].float().index_fill(-1, mask, -torch.inf), dim=-1)
        entropy += float(-(logp.exp() * logp).nan_to_num().sum()) / math.log(2)  # 0 * -inf at the mask token
        top, ids = logp.topk(min(MAX_CANDIDATES, logp.shape[-1]), dim=-1)
        top = top.exp()
        n_kept = (top >= STORE_MIN_PROB).sum(-1).clamp(min=1).tolist()
        hit = (ids == tokens[lo : lo + chunk, None]).float()
        where = torch.where(hit.any(-1), hit.argmax(-1), -1).tolist()
        for j, (k, xi) in enumerate(zip(n_kept, where)):
            xi = xi if xi < k else -1
            if k >= 2 or xi != 0:
                spots.append([lo + j, xi, [round(p, 7) for p in top[j, :k].tolist()]])
    return entropy, spots


@torch.no_grad()
def answer_stats(model: RowsFn, x: torch.Tensor, n_prompt: int, n_tokens: int, mask_id: int, block_length: int) -> dict:
    """Both detector passes on one answer (positions n_prompt .. n_prompt + n_tokens - 1 of `x`):
    {"k1" | "k2": {"entropy_bits": ..., "spots": ...}} with spot rows numbered from the answer's start."""
    attn = block_attention_mask(len(x) // block_length, block_length, x.device)
    position_ids = torch.arange(len(x), device=x.device)[None]
    answer = torch.arange(n_prompt, n_prompt + n_tokens, device=x.device)
    out = {}
    for name, classes in (("k1", [None]), ("k2", [0, 1])):
        entropy, spots = 0.0, []
        for r in classes:  # None: one pass, every token visible; r: answer positions r, r + 2, ... masked
            rows = answer if r is None else answer[r::2]
            if not len(rows):
                continue
            seq = x.clone()
            if r is not None:
                seq[rows] = mask_id
            e, s = position_stats(model(seq[None], attn, position_ids, rows[None])[0], x[rows], mask_id)
            step, offset = (1, 0) if r is None else (2, r)
            entropy += e
            spots += [[offset + step * j, xi, probs] for j, xi, probs in s]
        out[name] = {"entropy_bits": entropy, "spots": sorted(spots)}
    return out


def tempered(probs: list[float], tau: float, min_prob: float) -> np.ndarray:
    """q~: the candidates with probability >= min_prob (the top one always), at temperature tau."""
    p = np.asarray(probs, dtype=float)
    p = p[: max(1, int((p >= min_prob).sum()))] ** (1 / tau)
    return p / p.sum()


def watermark_spots(spots: list, tau: float, gate: float | None, min_prob: float) -> tuple[list, int]:
    """The (q~, index of the answer's token or -1) of every position that carries the watermark, and the number
    of other positions whose token is not the model's top one (polishing would set them to it)."""
    free, forced = [], 0
    for _, xi, probs in spots:
        q = tempered(probs, tau, min_prob)
        if len(q) >= 2 and (gate is None or probs[0] <= gate):
            free.append((q, xi if xi < len(q) else -1))
        elif xi != 0:
            forced += 1
    return free, forced


def evidence(free: list, forced: int) -> tuple[float, float]:
    """Bits the answer can carry (summed entropy of q~) and the expected number of tokens of the native answer
    that the first polishing sweep changes."""
    bits = sum(float(-(q * np.log2(q)).sum()) for q, _ in free)
    return bits, forced + sum(1.0 - (q[xi] if xi >= 0 else 0.0) for q, xi in free)


def simulate(free: list, eta: float, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """n draws of Lambda for a watermarked answer (a perfect fixed point drawn from q~) and n for the native
    answer itself under random keys."""
    lam1, lam0 = np.zeros(n), np.zeros(n)
    for q, xi in free:
        x = np.minimum(np.searchsorted(np.cumsum(q), rng.random(n)), len(q) - 1)
        lam1 += np.log((1 - eta) / q[x])
        p = q[xi] if xi >= 0 else 0.0
        match = np.log((1 - eta) / p) if p > 0 else 0.0
        lam0 += np.where(rng.random(n) < p, match, np.log(eta / (1 - p)))
    return lam1, lam0


def detection(lam1: list[np.ndarray], lam0: list[np.ndarray], alpha: float, pool: int,
              rng: np.random.Generator, n_pools: int = 200) -> dict[str, float]:
    """Predicted true-positive rate at false-positive rate alpha under both rules ("any text", "native null"),
    for one answer (pool 1) or `pool` random distinct answers with their Lambdas summed."""
    if pool > 1:
        if len(lam1) < pool:
            return {"any text": math.nan, "native null": math.nan}
        picks = [rng.choice(len(lam1), pool, replace=False) for _ in range(n_pools)]
        lam1 = [sum(lam1[i][rng.permutation(len(lam1[i]))] for i in pick) for pick in picks]
        lam0 = [sum(lam0[i][rng.permutation(len(lam0[i]))] for i in pick) for pick in picks]
    w, null = np.concatenate(lam1), np.concatenate(lam0)
    return {"any text": float((w >= math.log(1 / alpha)).mean()),
            "native null": float((w > np.quantile(null, 1 - alpha) + 1e-9).mean())}
