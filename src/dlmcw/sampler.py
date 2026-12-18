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
Differences from the reference: the mask token is never proposed (so every step resolves at least one
mask and the loop terminates), and greedy match with the reference is checked on the real model by
scripts/smoke.py rather than guaranteed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import torch

from dlmcw.kgw import green_lists, prev_bias, prev_seed
from dlmcw.watermark import gumbel_noise

# model(x, attention_mask, position_ids) -> logits of shape (1, len(x), vocab)
ModelFn = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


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


@torch.no_grad()
def generate(
    model: ModelFn,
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
) -> Generation:
    """Generate from a (1, prompt_len) prompt. `editing_threshold=None` turns editing off.

    temperature 0 is greedy; temperature > 0 needs exactly one of `key` (keyed Gumbel noise, fixed per
    position) or `seed` (fresh multinomial noise every step). `kgw_key` (greedy only) adds a green-list
    bias, scheme "position" or "prev" (`dlmcw.kgw`). `watermark_scope` is "all" or "fallback" (module docstring).
    """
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
    if kgw_scheme not in ("position", "prev") or watermark_scope not in ("all", "fallback"):
        raise ValueError(f"unknown kgw_scheme {kgw_scheme!r} or watermark_scope {watermark_scope!r}")
    watermarked = key is not None or kgw_key is not None
    kgw_seed = prev_seed(kgw_key) if kgw_key is not None and kgw_scheme == "prev" else None

    device = prompt_ids.device
    n_prompt = prompt_ids.shape[1]
    num_blocks = -(-(n_prompt + gen_length) // block_length)
    total = num_blocks * block_length
    rng = torch.Generator(device=device).manual_seed(seed) if seed is not None else None

    attn = block_attention_mask(num_blocks, block_length, device)
    position_ids = torch.arange(total, device=device)[None]
    x = torch.full((1, total), mask_id, dtype=torch.long, device=device)
    x[:, :n_prompt] = prompt_ids

    edits: list[Edit] = []
    n_forward = 0
    for b in range(n_prompt // block_length, num_blocks):
        start, end = b * block_length, (b + 1) * block_length
        cur = x[:, :end]
        block = x[0, start:end]  # view: writes go into x
        in_prompt = torch.arange(start, end, device=device) < n_prompt
        gen_pos = [max(i - n_prompt, 0) for i in range(start, end)]  # prompt slots are never written
        noise = green = None
        post_steps = 0
        while True:
            active = block == mask_id
            if not active.any():
                post_steps += 1
            if post_steps > max_post_steps:
                break

            logits = model(cur, attn[:, :, :end, :end], position_ids[:, :end])[0, start:end]
            logits = logits.index_fill(-1, torch.tensor([mask_id], device=device), -torch.inf)
            n_forward += 1
            vocab = logits.shape[-1]
            if key is not None and noise is None:
                noise = gumbel_noise(key, gen_pos, vocab).to(device)
            if kgw_key is None:
                tok, tok_prob, tok_probs = propose(logits, temperature, noise, rng)
            else:
                if kgw_seed is not None:  # depends on the current block, so recomputed every step
                    prev = int(x[0, start - 1]) if start > 0 else None
                    bias = prev_bias(logits, block, prev, mask_id, kgw_seed, kgw_gamma, kgw_delta)
                else:
                    if green is None:
                        green = green_lists(kgw_key, gen_pos, vocab, kgw_gamma).to(device)
                    bias = kgw_delta * green
                tok, tok_prob, tok_probs = propose(logits + bias.to(logits.dtype), temperature, None, rng)

            if not watermarked or watermark_scope == "all":  # decide by the proposal itself
                write, prob, probs = tok, tok_prob, tok_probs
            else:  # greedy decisions on the model's own distribution; the watermark only picks fallback tokens
                probs = torch.softmax(logits if temperature == 0 else logits.float() / temperature, dim=-1)
                prob, write = probs.max(dim=-1)
            commit = torch.zeros_like(active)
            if active.any():
                confident = active & (prob > threshold)
                if confident.any():
                    commit = confident
                else:  # topk, not argmax, to break ties the way the reference does
                    commit[torch.topk(torch.where(active, prob, -torch.inf), k=1).indices] = True
                    write = torch.where(commit, tok, write)

            edit = torch.zeros_like(active)
            if editing_threshold is not None:
                edit = ~active & ~in_prompt & (prob > editing_threshold) & (write != block)
                rows = edit.nonzero()[:, 0]
                if len(rows):
                    old = block[rows]
                    old_p = probs[rows, old].float().tolist()
                    ent = _entropy(logits[rows], temperature).tolist()
                    for j, i in enumerate(rows.tolist()):
                        edits.append(Edit(start + i - n_prompt, int(old[j]), int(write[i]), n_forward,
                                          old_p[j], float(prob[i]), ent[j], not bool(active.any())))

            change = commit | edit
            block[change] = write[change]

            if not active.any() and not edit.any():
                break
            if editing_threshold is None and not (block == mask_id).any():
                break  # the reference runs one more no-op pass here; skipping it changes nothing

        generated = x[0, n_prompt:end]
        if not (generated == mask_id).any() and (generated == eos_id).any():
            break

    out = x[0, n_prompt : n_prompt + gen_length].tolist()
    hit_eos = eos_id in out
    tokens = out[: out.index(eos_id)] if hit_eos else out
    return Generation(tokens=tokens, hit_eos=hit_eos, n_forward=n_forward, edits=edits)
