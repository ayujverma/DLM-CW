"""Keyed fixed-point watermark and its one-pass "masked set" variant (the watermark-design doc's methods),
with the final-context match detector they share.

T(x)_i = argmax_v [log q~_i(v | x) + G_i(v)]. q_i is the model's distribution at answer position i in a
detector pass, G_i(v) keyed Gumbel noise at answer position i (dlmcw.watermark.gumbel_noise; key it by the
prompt too, which the detector needs anyway, so different answers get independent noise). q~_i is q_i over the
candidates (q_i(v) >= min_prob, the top token always; never EOS or the mask token, so the answer keeps its
length) at temperature tau. With a gate, positions whose top probability is above it take the top token and
carry no mark. Positions without a mark take the top token too, or with keep_unmarked keep the token they have:
the match test never reads them, so either way the null is the same, and in the masked pass no read sees them.
The passes (`pass_`):
  * "masked": mask answer positions 0, 2, 4, ... and read them, once. Watermarking fills them with T. The
    rest of the text is unchanged, so a detector that masks the same positions sees exactly the input the
    watermark saw: nothing to converge.
  * "k2": the same for positions 0, 2, ... and then 1, 3, ...; polishing alternates the two classes, so
    neighbours never change together, until a whole sweep changes nothing (x = T(x)) or max_sweeps run out.
  * "k1": as k2 but nothing is masked, so each position also reads its own token (LLaDA's editor's view).
    T may then have no fixed point; the polish stops unconverged.
The noise is keyed by answer position; for the masked pass it can instead be seeded by each masked position's
two neighbours (`context_noise`), so a detector needs only the key and the answer, not the prompt.
This prototype watermarks a finished answer; the method would do it as decoding finishes each block.

The detector recomputes q and T on the final text. At the positions with two or more candidates, m_i =
[x_i == T(x)_i]. For a text that does not depend on the key, the m_i are independent Bernoulli(q~_i(x_i))
(Theorem 1 of the doc), so statistics of them have an exact null (dlmcw.detectors.match_p).
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import torch

from dlmcw.capacity import RowsFn
from dlmcw.sampler import block_attention_mask
from dlmcw.watermark import gumbel_noise

PASSES = ("masked", "k2", "k1")
CHUNK = 512  # rows per forward pass: (512, vocab) float32 logits are about 320 MB on LLaDA 2.1


@dataclass
class Marks:
    """One text under one pass, per answer position the pass reads, in answer order."""

    positions: np.ndarray  # answer positions (0 = first answer token)
    entropy: np.ndarray  # entropy (nats) of q_i (mask token and EOS excluded)
    free: np.ndarray  # carries the mark: two or more candidates (and top probability <= gate)
    q: np.ndarray  # q~_i(x_i); 0 where x_i is not a candidate
    matched: np.ndarray  # (keys, positions): x_i == T(x)_i


def first_of_each(ids: list[int]) -> np.ndarray:
    """Whether each id is the first of its value in the list."""
    first, seen = np.zeros(len(ids), dtype=bool), set()
    for j, c in enumerate(ids):
        first[j] = c not in seen
        seen.add(c)
    return first


class FixedPoint:
    """Watermarking and detection for one answer: positions n_prompt .. n_prompt + n_tokens - 1 of a sequence
    of `length` tokens, laid out as `dlmcw.capacity.full_sequence` makes it. min_prob=0 keeps every token."""

    def __init__(self, model: RowsFn, length: int, n_prompt: int, n_tokens: int, *, vocab_size: int, mask_id: int,
                 eos_id: int, block_length: int, pass_: str = "masked", tau: float = 1.0, min_prob: float = 1e-3,
                 gate: float | None = None, keep_unmarked: bool = False, device: torch.device | str = "cpu"):
        if pass_ not in PASSES or tau <= 0 or not 0 <= min_prob < 1 or not (gate is None or 0 < gate <= 1):
            raise ValueError(f"need pass_ in {PASSES}, tau > 0, 0 <= min_prob < 1 and 0 < gate <= 1, "
                             f"got {pass_}, {tau}, {min_prob}, {gate}")
        if length % block_length or not 0 < n_prompt + n_tokens <= length:
            raise ValueError(f"bad layout: length {length}, block {block_length}, prompt {n_prompt}, answer {n_tokens}")
        self.model, self.n_prompt, self.n_tokens, self.vocab_size = model, n_prompt, n_tokens, vocab_size
        self.mask_id, self.eos_id, self.pass_, self.tau, self.gate = mask_id, eos_id, pass_, tau, gate
        self.keep_unmarked = keep_unmarked
        self.floor = math.log(min_prob) if min_prob > 0 else -math.inf
        self.attn = block_attention_mask(length // block_length, block_length, device)
        self.position_ids = torch.arange(length, device=device)[None]
        answer = torch.arange(n_prompt, n_prompt + n_tokens, device=device)
        self.classes = [answer[0::2]] if pass_ == "masked" else [c for c in (answer[0::2], answer[1::2]) if len(c)]

    def _logq(self, x: torch.Tensor, rows: torch.Tensor) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        """(rows, log q there) in chunks of `rows` (one class, or for k1 any rows), read with all of `rows`
        masked unless the pass is k1."""
        seq = x.clone()
        if self.pass_ != "k1":
            seq[rows] = self.mask_id
        for lo in range(0, len(rows), CHUNK):
            part = rows[lo : lo + CHUNK]
            logits = self.model(seq[None], self.attn, self.position_ids, part[None])[0].float()
            logits[:, [self.mask_id, self.eos_id]] = -torch.inf
            yield part, torch.log_softmax(logits, dim=-1)

    def _update(self, logq: torch.Tensor, noise: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """T at these rows, which rows carry the mark, and log q~ (-inf off the candidates)."""
        top = logq.max(dim=-1, keepdim=True).values
        cand = ((logq >= self.floor) & (logq > -torch.inf)) | (logq == top)
        free = cand.sum(dim=-1) >= 2
        if self.gate is not None:
            free &= top[:, 0] <= math.log(self.gate)
        logt = torch.where(cand, logq / self.tau, -torch.inf)
        logt = logt - torch.logsumexp(logt, dim=-1, keepdim=True)
        return torch.where(free, (logt + noise).argmax(dim=-1), logq.argmax(dim=-1)), free, logt

    def noise(self, key: bytes) -> torch.Tensor:
        return gumbel_noise(key, list(range(self.n_tokens)), self.vocab_size).to(self.attn.device)

    def context_noise(self, x: torch.Tensor, key: bytes) -> tuple[torch.Tensor, list[int], np.ndarray]:
        """Noise for the masked pass seeded by each masked position's two neighbours in the answer instead of
        by its position (vocab_size stands for the answer's start and end). The pass never rewrites those
        neighbours, so a detector that has only the key and the answer rebuilds the same noise. Returns the
        noise over answer rows (on the CPU, zero outside the masked class), the context id of each class
        position, and whether it is the first of its id in the answer: positions with the same id share noise,
        so only first ones are independent marks; pooled answers count each id once too (first_of_each)."""
        if self.pass_ != "masked":
            raise ValueError("context seeds need the masked pass, which never rewrites a masked position's neighbours")
        v = self.vocab_size
        edge = [v] + x[self.n_prompt : self.n_prompt + self.n_tokens].tolist() + [v]
        rows = (self.classes[0] - self.n_prompt).tolist()
        ids = [edge[i] * (v + 1) + edge[i + 2] for i in rows]  # answer positions i - 1 and i + 1
        noise = torch.zeros(self.n_tokens, v)
        noise[rows] = gumbel_noise(key + b"/context", ids, v)
        return noise, ids, first_of_each(ids)

    def _noise_at(self, noise: torch.Tensor, rows: torch.Tensor, device: torch.device) -> torch.Tensor:
        return noise[(rows - self.n_prompt).to(noise.device)].to(device)

    def _t(self, x: torch.Tensor, rows: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        out = []
        for part, logq in self._logq(x, rows):
            t, free, _ = self._update(logq, self._noise_at(noise, part, logq.device))
            out.append(torch.where(free, t, x[part]) if self.keep_unmarked else t)
        return torch.cat(out)

    @torch.no_grad()
    def watermark(self, x: torch.Tensor, key: bytes, max_sweeps: int = 8,
                  noise: torch.Tensor | None = None) -> tuple[torch.Tensor, int, bool]:
        """(watermarked sequence, sweeps run, whether the last sweep changed nothing). The masked pass is done
        after its first sweep; its second only confirms that. `noise`: self.noise(key), if at hand."""
        x, noise = x.clone(), self.noise(key) if noise is None else noise
        for sweep in range(1, max_sweeps + 1):
            changed = 0
            for rows in self.classes:
                new = self._t(x, rows, noise)
                changed += int((new != x[rows]).sum())
                x[rows] = new
            if not changed:
                return x, sweep, True
        return x, max_sweeps, False

    @torch.no_grad()
    def detect(self, x: torch.Tensor, keys: list[bytes], noises: list[torch.Tensor] | None = None) -> Marks:
        """The passes over `x` run once and serve every key (`noises`: self.noise(key) per key if at hand, on
        any device)."""
        noises = noises if noises is not None else [self.noise(k) for k in keys]
        parts = []
        for rows in [torch.cat(self.classes)] if self.pass_ == "k1" else self.classes:  # k1: one pass reads all
            for part, logq in self._logq(x, rows):
                entropy = -(logq.exp() * logq).nan_to_num().sum(dim=-1)
                marks = []
                for noise in noises:
                    t, free, logt = self._update(logq, self._noise_at(noise, part, logq.device))
                    marks.append((t == x[part]).cpu())
                if not noises:
                    _, free, logt = self._update(logq, torch.zeros_like(logq))
                q = logt.gather(-1, x[part, None])[:, 0].cpu().double().exp()  # MPS has no float64
                matched = torch.stack(marks) if marks else torch.zeros((0, len(part)), dtype=torch.bool)
                parts.append([part - self.n_prompt, entropy.cpu().double(), free, q, matched])
        order = torch.cat([p[0] for p in parts]).cpu().argsort()
        cat = lambda j, dim=0: torch.cat([p[j].cpu() for p in parts], dim=dim).numpy()  # noqa: E731
        return Marks(cat(0)[order], cat(1)[order], cat(2)[order], cat(3)[order], cat(4, dim=1)[:, order])
