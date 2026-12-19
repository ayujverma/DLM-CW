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
With `threshold=1.0` every commit is a fallback commit, one token per step, so both scopes watermark
every token, as in the published setting.
  * "edit" (this repo's method): the block is drafted exactly as without a watermark (greedy, editing
    on). Then the watermark is written by editing passes over the finished block: at each generated
    position whose drafted token is a near-tie, the key chooses among the near-ties, tokens with at
    least `near_tie` times the probability of the model's top choice there (Gumbel: an exact keyed sample from the model's distribution
    restricted to them; green list: the near-tie with the highest logit plus bias). Elsewhere the text
    is left alone. Swaps go in at non-adjacent positions, and the next pass checks them with the whole
    block in view: if the model now wants to edit a token it was content with before (editing rule,
    a token outside its near-ties), all of that pass's swaps are undone; a swapped token that is no
    longer a near-tie is undone alone. Each position gets one decision. Both keys are per position, so
    a swap doesn't change any other position's green list or noise. At most `mark_passes` forward
    passes per block; the last one only checks.
Batching (`generate_batch`) runs many sequences through one forward pass per step. Each sequence keeps
its own state and makes the same decisions as `generate` would on the same logits; only the forward pass
is shared, so results can differ from `generate` by floating-point rounding in the model, not by logic.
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


@dataclass(frozen=True)
class Swap:
    """A watermark swap of scope "edit"."""

    position: int  # generated position
    old: int  # the drafted token
    new: int  # the key's choice among the near-ties
    forward: int  # the pass that made the swap
    kept: bool  # False if the next pass undid it


@dataclass
class Generation:
    tokens: list[int]  # generated tokens, up to and excluding the first EOS
    hit_eos: bool
    n_forward: int
    edits: list[Edit] = field(default_factory=list)  # every edit, including ones later cut off by EOS
    swaps: list[Swap] = field(default_factory=list)  # scope "edit" only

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
        near_tie: float = 0.5,
        mark_passes: int = 8,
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
        if temperature == 0 and ((key is not None and watermark_scope != "edit") or seed is not None):
            raise ValueError("greedy decoding (temperature 0) takes neither a key nor a seed")
        if temperature > 0 and (key is None) == (seed is None):
            raise ValueError("temperature > 0 needs exactly one of key (keyed Gumbel) or seed (multinomial)")
        if kgw_key is not None and (temperature != 0 or not math.isfinite(kgw_delta) or not 0 < kgw_gamma < 1):
            raise ValueError("kgw_key needs greedy decoding, a finite kgw_delta and 0 < kgw_gamma < 1")
        if kgw_scheme not in ("position", "prev") or watermark_scope not in ("all", "fallback", "edit"):
            raise ValueError(f"unknown kgw_scheme {kgw_scheme!r} or watermark_scope {watermark_scope!r}")
        if watermark_scope == "edit":
            if (key is None) == (kgw_key is None) or temperature != 0 or editing_threshold is None:
                raise ValueError('watermark_scope "edit" needs one of key or kgw_key, temperature 0 and editing on')
            if kgw_key is not None and kgw_scheme != "position":
                raise ValueError('watermark_scope "edit" needs kgw_scheme "position" (a swap would change "prev" lists)')
            if not 0 < near_tie <= 1 or mark_passes < 2:
                raise ValueError("need 0 < near_tie <= 1 and mark_passes >= 2")
        self.mask_id, self.eos_id = mask_id, eos_id
        self.gen_length, self.block_length = gen_length, block_length
        self.threshold, self.editing_threshold, self.max_post_steps = threshold, editing_threshold, max_post_steps
        self.temperature, self.key = temperature, key
        self.kgw_key, self.kgw_delta, self.kgw_gamma = kgw_key, kgw_delta, kgw_gamma
        self.kgw_seed = prev_seed(kgw_key) if kgw_key is not None and kgw_scheme == "prev" else None
        self.watermarked = key is not None or kgw_key is not None
        self.watermark_scope = watermark_scope
        self.near_tie, self.mark_passes = near_tie, mark_passes
        self.marking = False  # scope "edit": the current block is drafted and is being watermarked
        self.swaps: list[Swap] = []

        self.device = device = prompt_ids.device
        self.n_prompt = n_prompt = prompt_ids.shape[1]
        self.num_blocks = -(-(n_prompt + gen_length) // block_length)
        self.rng = torch.Generator(device=device).manual_seed(seed) if seed is not None else None
        self.x = torch.full((self.num_blocks * block_length,), mask_id, dtype=torch.long, device=device)
        self.x[:n_prompt] = prompt_ids[0]
        self.edits: list[Edit] = []
        self.n_forward = 0
        self.done = False
        self._start_block(n_prompt // block_length)
        self._next_forward()

    def _start_block(self, b: int) -> None:
        self.b = b
        self.start, self.end = b * self.block_length, (b + 1) * self.block_length
        self.block = self.x[self.start : self.end]  # view: writes go into x
        self.in_prompt = torch.arange(self.start, self.end, device=self.device) < self.n_prompt
        self.gen_pos = [max(i - self.n_prompt, 0) for i in range(self.start, self.end)]  # prompt slots are never written
        self.noise = self.green = None
        self.post_steps = 0

    def _end_block(self) -> None:
        """The block's draft is finished: watermark it (scope "edit"), else go on."""
        if self.watermark_scope == "edit" and self._start_marking():
            return
        self._finish_block()

    def _finish_block(self) -> None:
        generated = self.x[self.n_prompt : self.end]
        if (not (generated == self.mask_id).any() and (generated == self.eos_id).any()) or self.b + 1 == self.num_blocks:
            self.done = True
        else:
            self._start_block(self.b + 1)

    def _next_forward(self) -> None:
        """The loop-top check (count refinement-only passes), ending blocks until a forward pass is due."""
        while not self.done and not self.marking:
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
        if self.marking:
            if self._mark(logits):
                self.marking = False
                self._finish_block()
            self._next_forward()
            return
        vocab = logits.shape[-1]
        if self.watermark_scope == "edit":  # the draft is the unwatermarked one
            tok, tok_prob, tok_probs = propose(logits, temperature)
        elif self.kgw_key is None:
            if self.key is not None and self.noise is None:
                self.noise = gumbel_noise(self.key, self.gen_pos, vocab).to(logits.device)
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

        if not self.watermarked or self.watermark_scope != "fallback":  # decide by the proposal itself
            write, prob, probs = tok, tok_prob, tok_probs
        else:  # greedy decisions on the model's own distribution; the watermark only picks fallback tokens
            probs = torch.softmax(logits if temperature == 0 else logits.float() / temperature, dim=-1)
            prob, write = probs.max(dim=-1)
        commit = torch.zeros_like(active)
        if active.any():
            confident = active & (prob > self.threshold)
            if confident.any():
                commit = confident
            else:  # topk, not argmax, to break ties the way the reference does
                commit[torch.topk(torch.where(active, prob, -torch.inf), k=1).indices] = True
                write = torch.where(commit, tok, write)

        edit = torch.zeros_like(active)
        if self.editing_threshold is not None:
            edit = ~active & ~self.in_prompt & (prob > self.editing_threshold) & (write != block)
            rows = edit.nonzero()[:, 0]
            if len(rows):
                old = block[rows]
                old_p = probs[rows, old].float().tolist()
                ent = _entropy(logits[rows], temperature).tolist()
                for j, i in enumerate(rows.tolist()):
                    self.edits.append(Edit(start + i - self.n_prompt, int(old[j]), int(write[i]), self.n_forward,
                                           old_p[j], float(prob[i]), ent[j], not bool(active.any())))

        change = commit | edit
        block[change] = write[change]

        if (not active.any() and not edit.any()) or (
            self.editing_threshold is None and not (block == mask_id).any()  # the reference runs one more no-op pass
        ):
            self._end_block()
        self._next_forward()

    def _start_marking(self) -> bool:
        """Scope "edit": set up watermarking of the drafted block. False if it has no position to mark."""
        gen_index = torch.arange(self.start, self.end, device=self.device) - self.n_prompt
        eligible = ~self.in_prompt & (gen_index < self.gen_length)
        eos = (self.block == self.eos_id).nonzero()
        if len(eos):  # the answer ends here: leave EOS and everything after it alone
            eligible[int(eos[0, 0]) :] = False
        if not eligible.any():
            return False
        self.marking = True
        self.undecided = eligible
        self.swapped: tuple[torch.Tensor, torch.Tensor] | None = None  # (positions, drafted tokens) last pass
        self.content: torch.Tensor | None = None  # positions the editor didn't want to change, last pass
        self.mark_steps = 0
        return True

    def _mark(self, logits: torch.Tensor) -> bool:
        """One watermarking pass over the drafted block (scope "edit"). True when the block is finished."""
        block, vocab = self.block, logits.shape[-1]
        probs = torch.softmax(logits.float(), dim=-1)
        top_p, top = probs.max(dim=-1)
        near = probs >= self.near_tie * top_p[:, None]
        near[:, self.eos_id] = False  # a swap never ends or extends the answer
        current_near = near.gather(1, block[:, None])[:, 0]
        wants_edit = ~self.in_prompt & (top_p > self.editing_threshold) & (top != block) & ~current_near
        self.mark_steps += 1

        if self.swapped is not None:  # check the last pass's swaps in context
            pos, drafted = self.swapped
            self.swapped = None
            swapped = torch.zeros_like(wants_edit)
            swapped[pos] = True
            if (wants_edit & self.content & ~swapped).any():
                undo = torch.ones_like(pos, dtype=torch.bool)
            else:
                undo = ~current_near[pos]
            for i, old, new, u in zip(pos.tolist(), drafted.tolist(), block[pos].tolist(), undo.tolist()):
                self.swaps.append(Swap(self.start + i - self.n_prompt, old, new, self.n_forward - 1, not u))
            block[pos[undo]] = drafted[undo]
            if undo.any():  # these logits saw the undone swaps: decide nothing new on them
                self.content = None
                return self.mark_steps >= self.mark_passes
        self.content = ~wants_edit
        if self.mark_steps >= self.mark_passes:  # no pass left to check a new swap
            return True

        if self.key is not None:
            if self.noise is None:
                self.noise = gumbel_noise(self.key, self.gen_pos, vocab).to(logits.device)
            score = torch.log(probs) + self.noise  # Gumbel-max: a keyed sample of probs restricted to `near`
        else:
            if self.green is None:
                self.green = green_lists(self.kgw_key, self.gen_pos, vocab, self.kgw_gamma).to(logits.device)
            score = logits.float() + self.kgw_delta * self.green
        choice = torch.where(near, score, -torch.inf).argmax(dim=-1)
        # Only where the drafted token is itself a near-tie: elsewhere the draft stays as the model left it.
        change = self.undecided & current_near & (choice != block)
        self.undecided &= change  # elsewhere the decision is made: keep the drafted token
        picked, last = [], -2
        for i in change.nonzero()[:, 0].tolist():  # no two neighbours in one pass
            if i - last >= 2:
                picked.append(i)
                last = i
        if not picked:
            return True
        pos = torch.tensor(picked, device=block.device)
        self.swapped = (pos, block[pos].clone())
        block[pos] = choice[pos]
        self.undecided[pos] = False
        return False

    def result(self) -> Generation:
        out = self.x[self.n_prompt : self.n_prompt + self.gen_length].tolist()
        hit_eos = self.eos_id in out
        tokens = out[: out.index(self.eos_id)] if hit_eos else out
        return Generation(
            tokens=tokens, hit_eos=hit_eos, n_forward=self.n_forward, edits=self.edits, swaps=self.swaps
        )


@torch.no_grad()
def generate(model: ModelFn, prompt_ids: torch.Tensor, **settings) -> Generation:
    """Generate from a (1, prompt_len) prompt; `settings` are `Decoder`'s (mask_id and eos_id required).

    `editing_threshold=None` turns editing off. temperature 0 is greedy; temperature > 0 needs exactly one of
    `key` (keyed Gumbel noise, fixed per position) or `seed` (fresh multinomial noise every step). `kgw_key`
    (greedy only) adds a green-list bias, scheme "position" or "prev" (`dlmcw.kgw`). `watermark_scope` is
    "all" or "fallback" (module docstring).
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
