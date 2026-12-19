"""Block-wise refinement sampler for LLaDA 2.1, with switchable token editing and an optional watermark.

The loop follows LLaDA2.1-mini's own `model.generate` (batch size 1, Hugging Face snapshot 20e64e2):
  * The output is split into blocks of `block_length`. Each block attends to itself and earlier blocks.
  * Each step, every masked position in the block proposes a token. Proposals with probability above
    `threshold` are committed, or the single most confident one if none clears it.
  * Editing (when `editing_threshold` is not None): a committed, non-prompt position is overwritten when
    the model now proposes a different token with probability above `editing_threshold`. After the
    block has no masks left, refinement continues for up to `max_post_steps` steps while edits happen.
  * Generation stops after the first block that leaves the output fully unmasked and containing EOS.

Unwatermarked proposals: temperature 0 is greedy, with the same ops as the reference; temperature > 0
with `seed` is a fresh multinomial draw every step, like the reference (but a separate RNG).

Watermarks: keyed Gumbel-max (`key`, temperature > 0, noise fixed per (key, position), `dlmcw.watermark`),
or a green-list logit bias on greedy decoding (`kgw_key`, `dlmcw.kgw`): per position ("position") or on
the previous token in expectation over the context, as in Gloaguen et al. 2025 ("prev"). A key never
used for detection is the control. `watermark_scope` says which decisions see the watermark:
  * "all": every decision is made on the watermarked proposal and its probability, as the published
    diffusion-LM watermarks do (Gumbel: Bagchi et al.; green list: Gloaguen et al., who also remask by
    the watermarked logits). The editor sees the watermark too. Those methods were evaluated on models
    that commit one token per step; under LLaDA 2.1's parallel threshold commits this garbled answers
    on the Mac: fixed Gumbel noise holds back slots whose noise favours an unlikely token until the
    fallback forces it in, and a green-list bias pushes uncertain green tokens past the threshold in
    neighbouring slots at once ("ducks ducks").
  * "fallback": every decision is greedy on the model's own distribution, and the watermark only picks
    the token of a fallback commit (one slot, no position clears `threshold`). The editor is the model's
    own. For Gumbel that token is an exact sample, since no earlier decision used its noise. This
    mirrors native sampling, which with thresholds of 0.5 or more is random only in fallback commits.
  * "commit": every commit is decided on the watermarked proposal, as in "all", but the editor decides
    on the model's own distribution and so cannot see the watermark. Editing off, it equals "all". It
    separates what a self-correcting editor does to a watermark it doesn't know about from what a
    watermark-aware editor ("all") does.
With `threshold=1.0` every commit is a fallback commit, one token per step, so every scope watermarks
every committed token, as in the published setting.
Batching (`generate_batch`) runs many sequences through one forward pass per step. Each sequence keeps
its own state and makes the same decisions as `generate` would on the same logits; only the forward pass
is shared, so results can differ from `generate` by floating-point rounding in the model, not by logic.
`self_correct` runs the editor alone over a finished answer, as decoding does on each block once its masks
are gone (to see what self-correction does to an answer watermarked after decoding).
Differences from the reference: the mask token is never proposed (so every step resolves at least one
mask and the loop terminates), and greedy match with the reference is checked on the real model by
scripts/smoke.py rather than guaranteed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Iterable, Iterator

import torch

from dlmcw.kgw import green_lists, prev_bias, prev_seed
from dlmcw.watermark import gumbel_noise

# model(x, attention_mask, position_ids) -> logits of shape (1, len(x), vocab)
ModelFn = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]
# model(x, attention_mask, position_ids, rows) -> logits of shape (B, rows.shape[1], vocab) at `rows` of each
# sequence. x is (B, L), right-padded; attention_mask is (B, 1, L, L) with 1 (attend), 0 (blocked by block
# causality) or -1 (padding); a padding row attends only to itself, so no row is fully masked.
BatchModelFn = Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class Edit:
    position: int  # generated position (0 = first token after the prompt)
    old: int
    new: int
    forward: int  # which forward pass made the edit (1-based)
    old_probability: float  # model probability of the old token at that pass (tempered if T > 0)
    new_probability: float  # model probability of the new token, before any Gumbel noise
    entropy: float  # entropy (nats) of the model's distribution at that position
    post_refinement: bool  # True if the block had no masks left (editing-only pass)


@dataclass
class Generation:
    tokens: list[int]  # generated tokens, up to and excluding the first EOS
    hit_eos: bool
    n_forward: int
    edits: list[Edit] = field(default_factory=list)  # every edit, including ones later cut off by EOS
    # Per token, from its last write (commit or edit): its probability in the distribution that decision was
    # made on (tempered if T > 0; see watermark_scope), and whether the keyed Gumbel proposal made it, in which
    # case the token is argmax(log p + G) at its position (what an oracle detector would know).
    token_probs: list[float] = field(default_factory=list)
    token_keyed: list[bool] = field(default_factory=list)

    @property
    def visible_edits(self) -> list[Edit]:
        """Edits at positions that are in the returned answer (EOS position excluded)."""
        return [e for e in self.edits if 0 <= e.position < len(self.tokens)]


def block_attention_mask(num_blocks: int, block_length: int, device: torch.device) -> torch.Tensor:
    """(1, 1, L, L) mask of ones and zeros: block i attends to blocks 0..i.

    Model wrappers must turn this into whatever their attention expects (see `LLaDA21.forward`).
    """
    blocks = torch.tril(torch.ones(num_blocks, num_blocks, device=device))
    full = blocks.repeat_interleave(block_length, dim=0).repeat_interleave(block_length, dim=1)
    return full[None, None]


def propose(
    logits: torch.Tensor,
    temperature: float,
    noise: torch.Tensor | None = None,
    rng: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (token, its probability, full probabilities) per row of `logits` (shape (n, vocab))."""
    if temperature == 0.0:
        # Same ops and dtype as the reference sampler.
        probs = torch.softmax(logits, dim=-1)
        tok = logits.argmax(dim=-1)
    else:
        scaled = logits.float() / temperature
        probs = torch.softmax(scaled, dim=-1)
        if noise is not None:
            tok = (scaled + noise).argmax(dim=-1)
        else:
            tok = torch.multinomial(probs, num_samples=1, generator=rng)[:, 0]
    return tok, probs.gather(-1, tok[:, None])[:, 0], probs


def _entropy(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    logp = torch.log_softmax(logits.float() / (temperature or 1.0), dim=-1)
    return -(logp.exp() * logp).nan_to_num().sum(dim=-1)


class Decoder:
    """One sequence's refinement state, advanced one forward pass at a time by `generate` or `generate_batch`.

    Arguments are those of `generate`. After construction and after each `step`, either `done` is True or
    the next forward pass is needed on `x[:end]`, with logits for positions `start:end`.
    """

    def __init__(
        self,
        prompt_ids: torch.Tensor,
        *,
        mask_id: int,
        eos_id: int,
        gen_length: int = 512,
        block_length: int = 32,
        threshold: float = 0.7,
        editing_threshold: float | None = 0.5,
        max_post_steps: int = 16,
        temperature: float = 0.0,
        key: bytes | None = None,
        seed: int | None = None,
        kgw_key: bytes | None = None,
        kgw_delta: float = 2.0,
        kgw_gamma: float = 0.25,
        kgw_scheme: str = "position",
        watermark_scope: str = "fallback",
    ):
        if prompt_ids.ndim != 2 or prompt_ids.shape[0] != 1:
            raise ValueError(f"prompt_ids must have shape (1, n), got {tuple(prompt_ids.shape)}")
        if (prompt_ids == mask_id).any():
            raise ValueError("prompt contains the mask token")
        if mask_id == eos_id:
            raise ValueError("mask_id and eos_id must differ")
        if gen_length <= 0 or block_length <= 0 or max_post_steps < 0:
            raise ValueError("need gen_length > 0, block_length > 0 and max_post_steps >= 0")
        if not 0 <= threshold <= 1 or (editing_threshold is not None and not 0 <= editing_threshold <= 1):
            raise ValueError("threshold and editing_threshold must be in [0, 1]")
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError(f"temperature must be finite and >= 0, got {temperature}")
        if temperature == 0 and (key is not None or seed is not None):
            raise ValueError("greedy decoding (temperature 0) takes neither a key nor a seed")
        if temperature > 0 and (key is None) == (seed is None):
            raise ValueError("temperature > 0 needs exactly one of key (keyed Gumbel) or seed (multinomial)")
        if kgw_key is not None and (temperature != 0 or not math.isfinite(kgw_delta) or not 0 < kgw_gamma < 1):
            raise ValueError("kgw_key needs greedy decoding, a finite kgw_delta and 0 < kgw_gamma < 1")
        if kgw_scheme not in ("position", "prev") or watermark_scope not in ("all", "fallback", "commit"):
            raise ValueError(f"unknown kgw_scheme {kgw_scheme!r} or watermark_scope {watermark_scope!r}")
        self.mask_id, self.eos_id = mask_id, eos_id
        self.gen_length, self.block_length = gen_length, block_length
        self.threshold, self.editing_threshold, self.max_post_steps = threshold, editing_threshold, max_post_steps
        self.temperature, self.key = temperature, key
        self.kgw_key, self.kgw_delta, self.kgw_gamma = kgw_key, kgw_delta, kgw_gamma
        self.kgw_seed = prev_seed(kgw_key) if kgw_key is not None and kgw_scheme == "prev" else None
        self.watermarked = key is not None or kgw_key is not None
        self.watermark_scope = watermark_scope

        self.device = device = prompt_ids.device
        self.n_prompt = n_prompt = prompt_ids.shape[1]
        self.num_blocks = -(-(n_prompt + gen_length) // block_length)
        self.rng = torch.Generator(device=device).manual_seed(seed) if seed is not None else None
        self.x = torch.full((self.num_blocks * block_length,), mask_id, dtype=torch.long, device=device)
        self.x[:n_prompt] = prompt_ids[0]
        self.edits: list[Edit] = []
        self.written_prob = torch.full((len(self.x),), math.nan, device=device)  # see Generation.token_probs
        self.written_keyed = torch.zeros(len(self.x), dtype=torch.bool, device=device)
        self.n_forward = 0
        self.done = False
        self._start_block(n_prompt // block_length)
        self._next_forward()

    def _start_block(self, b: int) -> None:
        self.b = b
        self.start, self.end = b * self.block_length, (b + 1) * self.block_length
        self.block = self.x[self.start : self.end]  # views: writes go into x and the written_* records
        self.block_prob, self.block_keyed = self.written_prob[self.start : self.end], self.written_keyed[self.start : self.end]
        self.in_prompt = torch.arange(self.start, self.end, device=self.device) < self.n_prompt
        self.gen_pos = [max(i - self.n_prompt, 0) for i in range(self.start, self.end)]  # prompt slots are never written
        self.noise = self.green = None
        self.post_steps = 0

    def _end_block(self) -> None:
        generated = self.x[self.n_prompt : self.end]
        if (not (generated == self.mask_id).any() and (generated == self.eos_id).any()) or self.b + 1 == self.num_blocks:
            self.done = True
        else:
            self._start_block(self.b + 1)

    def _next_forward(self) -> None:
        """The loop-top check (count refinement-only passes), ending blocks until a forward pass is due."""
        while not self.done:
            if not (self.block == self.mask_id).any():
                self.post_steps += 1
            if self.post_steps <= self.max_post_steps:
                return
            self._end_block()

    def step(self, logits: torch.Tensor) -> None:
        """Apply one forward pass: `logits` has shape (block_length, vocab) for positions start:end."""
        if self.done:
            raise RuntimeError("step() on a finished Decoder")
        mask_id, block, start, temperature = self.mask_id, self.block, self.start, self.temperature
        active = block == mask_id
        logits = logits.index_fill(-1, torch.tensor([mask_id], device=logits.device), -torch.inf)
        self.n_forward += 1
        vocab = logits.shape[-1]
        if self.key is not None and self.noise is None:
            self.noise = gumbel_noise(self.key, self.gen_pos, vocab).to(logits.device)
        if self.kgw_key is None:
            tok, tok_prob, tok_probs = propose(logits, temperature, self.noise, self.rng)
        else:
            if self.kgw_seed is not None:  # depends on the current block, so recomputed every step
                prev = int(self.x[start - 1]) if start > 0 else None
                bias = prev_bias(logits, block, prev, mask_id, self.kgw_seed, self.kgw_gamma, self.kgw_delta)
            else:
                if self.green is None:
                    self.green = green_lists(self.kgw_key, self.gen_pos, vocab, self.kgw_gamma).to(logits.device)
                bias = self.kgw_delta * self.green
            tok, tok_prob, tok_probs = propose(logits + bias.to(logits.dtype), temperature, None, self.rng)

        own = None  # the model's own distribution, where a decision must not see the watermark
        if not self.watermarked or self.watermark_scope in ("all", "commit"):  # decide by the proposal itself
            write, prob, probs = tok, tok_prob, tok_probs
            if self.watermarked and self.watermark_scope == "commit":
                own = torch.softmax(logits if temperature == 0 else logits.float() / temperature, dim=-1)
        else:  # greedy decisions on the model's own distribution; the watermark only picks fallback tokens
            probs = torch.softmax(logits if temperature == 0 else logits.float() / temperature, dim=-1)
            prob, write = probs.max(dim=-1)
        commit = torch.zeros_like(active)
        keyed = self.key is not None and self.watermark_scope in ("all", "commit")  # commits decided by the key
        if active.any():
            confident = active & (prob > self.threshold)
            if confident.any():
                commit = confident
            else:  # topk, not argmax, to break ties the way the reference does
                commit[torch.topk(torch.where(active, prob, -torch.inf), k=1).indices] = True
                write = torch.where(commit, tok, write)
                keyed = self.key is not None

        edit = torch.zeros_like(active)
        if self.editing_threshold is not None:
            if own is None:
                edit_write, edit_prob, edit_probs = write, prob, probs
            else:  # scope "commit": the editor is the model's own
                edit_probs = own
                edit_prob, edit_write = own.max(dim=-1)
            edit = ~active & ~self.in_prompt & (edit_prob > self.editing_threshold) & (edit_write != block)
            rows = edit.nonzero()[:, 0]
            if len(rows):
                old = block[rows]
                old_p = edit_probs[rows, old].float().tolist()
                ent = _entropy(logits[rows], temperature).tolist()
                for j, i in enumerate(rows.tolist()):
                    self.edits.append(Edit(start + i - self.n_prompt, int(old[j]), int(edit_write[i]), self.n_forward,
                                           old_p[j], float(edit_prob[i]), ent[j], not bool(active.any())))
            block[edit] = edit_write[edit]
            self.block_prob[edit] = edit_probs[edit].gather(-1, edit_write[edit][:, None])[:, 0].float()
            self.block_keyed[edit] = self.key is not None and self.watermark_scope == "all"
        block[commit] = write[commit]
        self.block_prob[commit] = probs[commit].gather(-1, write[commit][:, None])[:, 0].float()
        self.block_keyed[commit] = keyed

        if (not active.any() and not edit.any()) or (
            self.editing_threshold is None and not (block == mask_id).any()  # the reference runs one more no-op pass
        ):
            self._end_block()
        self._next_forward()

    def result(self) -> Generation:
        out = self.x[self.n_prompt : self.n_prompt + self.gen_length].tolist()
        hit_eos = self.eos_id in out
        tokens = out[: out.index(self.eos_id)] if hit_eos else out
        answer = slice(self.n_prompt, self.n_prompt + len(tokens))
        return Generation(tokens=tokens, hit_eos=hit_eos, n_forward=self.n_forward, edits=self.edits,
                          token_probs=self.written_prob[answer].tolist(), token_keyed=self.written_keyed[answer].tolist())


@torch.no_grad()
def generate(model: ModelFn, prompt_ids: torch.Tensor, **settings) -> Generation:
    """Generate from a (1, prompt_len) prompt; `settings` are `Decoder`'s (mask_id and eos_id required).

    `editing_threshold=None` turns editing off. temperature 0 is greedy; temperature > 0 needs exactly one of
    `key` (keyed Gumbel noise, fixed per position) or `seed` (fresh multinomial noise every step). `kgw_key`
    (greedy only) adds a green-list bias, scheme "position" or "prev" (`dlmcw.kgw`). `watermark_scope` is
    "all", "fallback" or "commit" (module docstring).
    """
    dec = Decoder(prompt_ids, **settings)
    device = prompt_ids.device
    attn = block_attention_mask(dec.num_blocks, dec.block_length, device)
    position_ids = torch.arange(len(dec.x), device=device)[None]
    while not dec.done:
        end = dec.end
        dec.step(model(dec.x[None, :end], attn[:, :, :end, :end], position_ids[:, :end])[0, dec.start : end])
    return dec.result()


@torch.no_grad()
def generate_batch(
    model: BatchModelFn, decoders: Iterable[Decoder], batch_size: int
) -> Iterator[tuple[int, Generation]]:
    """Run `decoders` (all on one device, same block_length and mask_id) with up to `batch_size` per forward.

    A finished sequence's slot is refilled from `decoders` at once (continuous batching). Yields
    (index in `decoders`, Generation) as each sequence finishes, so not in input order.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    pending = iter(enumerate(decoders))
    active: list[tuple[int, Decoder]] = []
    while True:
        while len(active) < batch_size:
            nxt = next(pending, None)
            if nxt is None:
                break
            if nxt[1].done:
                yield nxt[0], nxt[1].result()
            else:
                active.append(nxt)
        if not active:
            return
        decs = [d for _, d in active]
        block_length, device = decs[0].block_length, decs[0].device
        if any(d.block_length != block_length or d.mask_id != decs[0].mask_id for d in decs):
            raise ValueError("decoders in one batch need the same block_length and mask_id")
        ends = torch.tensor([d.end for d in decs], device=device)
        length = int(ends.max())
        x = torch.full((len(decs), length), decs[0].mask_id, dtype=torch.long, device=device)
        for r, d in enumerate(decs):
            x[r, : d.end] = d.x[: d.end]
        pos = torch.arange(length, device=device)
        blk = pos // block_length
        real = pos[None, :] < ends[:, None]  # (B, L)
        # 1 within each sequence's block-causal pattern, 0 where only block causality blocks, -1 on padding;
        # a padding row attends to itself alone
        both_real = real[:, :, None] & real[:, None, :]
        allowed = both_real & (blk[None, :, None] >= blk[None, None, :])
        allowed |= torch.eye(length, dtype=torch.bool, device=device)[None] & ~real[:, :, None]
        attn = allowed.to(torch.int8) - (~(allowed | both_real)).to(torch.int8)  # int8: (B, L, L) can be large
        position_ids = torch.where(real, pos[None, :], 0)
        rows = torch.stack([torch.arange(d.start, d.end, device=device) for d in decs])
        logits = model(x, attn[:, None], position_ids, rows)
        still = []
        for r, (i, d) in enumerate(active):
            d.step(logits[r])
            if d.done:
                yield i, d.result()
            else:
                still.append((i, d))
        active = still


@torch.no_grad()
def self_correct(
    model: BatchModelFn,
    x: torch.Tensor,
    n_prompt: int,
    n_tokens: int,
    *,
    mask_id: int,
    eos_id: int,
    block_length: int = 32,
    editing_threshold: float = 0.5,
    max_post_steps: int = 16,
) -> tuple[torch.Tensor, int, int, int]:
    """`Decoder`'s editor run over a finished answer: positions n_prompt .. n_prompt + n_tokens - 1 of `x`, which
    holds whole blocks. As decoding does once a block has no masks left, block by block each pass reads blocks
    0..b and overwrites every answer position of block b whose top token (mask token excluded) differs and has
    probability above `editing_threshold`, until a pass edits nothing or `max_post_steps` passes have run. The
    proposals are the model's own, so the editor cannot see a watermark, as with scope "commit". Unlike decoding
    it never writes EOS and leaves the positions after the answer alone, so the answer keeps its length.
    Returns (edited copy of x, tokens overwritten, forward passes, answer positions where the editor's proposal
    was EOS and was skipped)."""
    end_answer = n_prompt + n_tokens
    if len(x) % block_length or not 0 <= n_prompt < end_answer <= len(x):
        raise ValueError(f"bad layout: length {len(x)}, block {block_length}, prompt {n_prompt}, answer {n_tokens}")
    x = x.clone()
    attn = block_attention_mask(len(x) // block_length, block_length, x.device)
    position_ids = torch.arange(len(x), device=x.device)[None]
    mask = torch.tensor([mask_id], device=x.device)
    wants_eos = torch.zeros(len(x), dtype=torch.bool, device=x.device)
    edits = passes = 0
    for b in range(n_prompt // block_length, -(-end_answer // block_length)):
        end = (b + 1) * block_length
        rows = torch.arange(max(b * block_length, n_prompt), min(end, end_answer), device=x.device)
        for _ in range(max_post_steps):
            logits = model(x[None, :end], attn[:, :, :end, :end], position_ids[:, :end], rows[None])[0]
            passes += 1
            prob, tok = torch.softmax(logits.index_fill(-1, mask, -torch.inf), dim=-1).max(dim=-1)
            confident = prob > editing_threshold
            wants_eos[rows[confident & (tok == eos_id)]] = True
            edit = confident & (tok != x[rows]) & (tok != eos_id)
            if not edit.any():
                break
            x[rows[edit]] = tok[edit]
            edits += int(edit.sum())
    return x, edits, passes, int(wants_eos.sum())
