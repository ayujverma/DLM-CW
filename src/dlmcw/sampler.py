"""Block-wise refinement sampler for LLaDA 2.1, with switchable token editing and an optional watermark.

The loop follows LLaDA2.1-mini's own `model.generate` (batch size 1):
  * The output is split into blocks of `block_length`. Each block attends to itself and earlier blocks.
  * Each step, every masked position in the block proposes a token. Proposals with probability above
    `threshold` are committed, or the single most confident one if none clears it.
  * Editing (when `editing_threshold` is not None): a committed, non-prompt position is overwritten when
    the model now proposes a different token with probability above `editing_threshold`. After the
    block has no masks left, refinement continues for up to `max_post_steps` steps while edits happen.
  * Generation stops after the first block that leaves the output fully unmasked and containing EOS.

The one change from the reference is how proposals are drawn. With temperature 0 they are greedy,
exactly as in the reference. With temperature > 0 they are Gumbel-max samples keyed on (key, position),
see `dlmcw.watermark`, so an unwatermarked run is the same sampler with a key that is never used
for detection.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import torch

from dlmcw.watermark import gumbel_noise

# model(x, attention_mask, position_ids) -> logits of shape (1, len(x), vocab)
ModelFn = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class Edit:
    position: int  # generated position (0 = first token after the prompt)
    old: int
    new: int
    forward: int  # which forward pass made the edit (1-based)


@dataclass
class Generation:
    tokens: list[int]  # generated tokens, up to and excluding the first EOS
    hit_eos: bool
    n_forward: int
    edits: list[Edit] = field(default_factory=list)


def block_attention_mask(num_blocks: int, block_length: int, device: torch.device) -> torch.Tensor:
    """(1, 1, L, L) mask of ones and zeros: block i attends to blocks 0..i."""
    blocks = torch.tril(torch.ones(num_blocks, num_blocks, device=device))
    full = blocks.repeat_interleave(block_length, dim=0).repeat_interleave(block_length, dim=1)
    return full[None, None]


def propose(
    logits: torch.Tensor, temperature: float, noise: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (token, probability of that token) per row of `logits` (shape (n, vocab))."""
    if temperature == 0.0:
        # Same ops and dtype as the reference sampler, so greedy runs match it exactly.
        tok = logits.argmax(dim=-1)
        prob = torch.softmax(logits, dim=-1).gather(-1, tok[:, None])[:, 0]
        return tok, prob
    scaled = logits.float() / temperature
    tok = (scaled + noise).argmax(dim=-1)
    prob = torch.softmax(scaled, dim=-1).gather(-1, tok[:, None])[:, 0]
    return tok, prob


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
) -> Generation:
    """Generate from a (1, prompt_len) prompt. `editing_threshold=None` turns editing off."""
    if prompt_ids.ndim != 2 or prompt_ids.shape[0] != 1:
        raise ValueError(f"prompt_ids must have shape (1, n), got {tuple(prompt_ids.shape)}")
    if temperature < 0:
        raise ValueError(f"temperature must be >= 0, got {temperature}")
    if temperature > 0 and key is None:
        raise ValueError("temperature > 0 needs a key (use a never-detected key for unwatermarked runs)")
    if temperature == 0 and key is not None:
        raise ValueError("a watermark key needs temperature > 0; greedy decoding cannot carry it")

    device = prompt_ids.device
    n_prompt = prompt_ids.shape[1]
    num_blocks = -(-(n_prompt + gen_length) // block_length)
    total = num_blocks * block_length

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
        noise = None
        post_steps = 0
        while True:
            active = block == mask_id
            if not active.any():
                post_steps += 1
            if post_steps > max_post_steps:
                break

            logits = model(cur, attn[:, :, :end, :end], position_ids[:, :end])[0, start:end]
            n_forward += 1
            if temperature > 0 and noise is None:
                gen_pos = [max(i - n_prompt, 0) for i in range(start, end)]
                noise = gumbel_noise(key, gen_pos, logits.shape[-1]).to(device)
            tok, prob = propose(logits, temperature, noise)

            commit = torch.zeros_like(active)
            if active.any():
                confident = active & (prob > threshold)
                if confident.any():
                    commit = confident
                else:
                    commit[torch.where(active, prob, -torch.inf).argmax()] = True

            edit = torch.zeros_like(active)
            if editing_threshold is not None:
                edit = ~active & ~in_prompt & (prob > editing_threshold) & (tok != block)
                for i in edit.nonzero()[:, 0].tolist():
                    edits.append(Edit(start + i - n_prompt, int(block[i]), int(tok[i]), n_forward))

            change = commit | edit
            block[change] = tok[change]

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
