"""Batched generation makes the same decisions as one sequence at a time (tiny CPU model, float32)."""

import math

import pytest
import torch
from conftest import EOS_ID, MASK_ID, TinyBlockModel

from dlmcw.sampler import Decoder, block_attention_mask, generate, generate_batch

SETTINGS = [
    dict(),  # greedy, editing on
    dict(editing_threshold=None),
    dict(editing_threshold=0.0, max_post_steps=3),  # edits nearly every pass
    dict(threshold=1.0),  # one token per step
    dict(temperature=1.0, key=b"wm"),
    dict(temperature=1.0, key=b"wm", watermark_scope="all"),
    dict(temperature=1.0, seed=7),
    dict(kgw_key=b"wm", kgw_scheme="prev", watermark_scope="all"),
    dict(kgw_key=b"wm", kgw_scheme="position", kgw_delta=4.0),
    dict(temperature=1.0, key=b"wm", watermark_scope="commit"),
    dict(kgw_key=b"wm", kgw_scheme="prev", watermark_scope="commit", editing_threshold=0.0, max_post_steps=3),
]
PROMPT_LENGTHS = [3, 10, 15, 16, 21]  # inside, at and across block boundaries (block_length 8)


def requests():
    out = []
    for k, settings in enumerate(SETTINGS):
        for n in PROMPT_LENGTHS:
            prompt = torch.tensor([[1 + (7 * k + 3 * i + n) % 50 for i in range(n)]])
            out.append((prompt, dict(mask_id=MASK_ID, eos_id=EOS_ID, gen_length=40, block_length=8, **settings)))
    return out


def same(a, b):
    """Same decisions; the recorded probabilities may differ by float32 rounding of the batched forward."""

    def decisions(g):
        return g.tokens, g.hit_eos, g.n_forward, [(e.position, e.old, e.new, e.forward, e.post_refinement) for e in g.edits]

    def close(x, y):
        return all(math.isclose(getattr(x, f), getattr(y, f), rel_tol=1e-5, abs_tol=1e-5) for f in FLOATS)

    return (decisions(a) == decisions(b) and all(close(x, y) for x, y in zip(a.edits, b.edits))
            and a.token_keyed == b.token_keyed
            and all(math.isclose(x, y, rel_tol=1e-5, abs_tol=1e-5) for x, y in zip(a.token_probs, b.token_probs)))


FLOATS = ("old_probability", "new_probability", "entropy")


@pytest.mark.parametrize("batch_size", [1, 4, 64])
def test_batch_matches_one_at_a_time(batch_size):
    model = TinyBlockModel()
    reqs = requests()
    alone = [generate(model, prompt, **settings) for prompt, settings in reqs]
    got = dict(generate_batch(model.rows, (Decoder(p, **s) for p, s in reqs), batch_size))
    assert sorted(got) == list(range(len(reqs)))  # every request exactly once
    mismatched = [i for i in range(len(reqs)) if not same(got[i], alone[i])]
    assert not mismatched
    assert any(g.edits for g in alone) and any(not g.hit_eos for g in alone) and any(g.hit_eos for g in alone)


def test_padding_and_neighbours_do_not_leak():
    """A sequence's logits don't depend on what else is in the batch or on the padding content."""
    model = TinyBlockModel()
    short = Decoder(torch.tensor([[5, 6, 7]]), mask_id=MASK_ID, eos_id=EOS_ID, gen_length=8, block_length=8)
    long = Decoder(torch.tensor([list(range(1, 30))]), mask_id=MASK_ID, eos_id=EOS_ID, gen_length=8, block_length=8)
    start, end = short.start, short.end  # the first forward's block; stepping moves them on
    alone = model(short.x[None, :end].clone(), torch.ones(1, 1, end, end), torch.arange(end)[None])

    first = []  # logits of the first batched forward, and the same forward with other padding

    def spy(x, attention_mask, position_ids, rows):
        logits = model.rows(x, attention_mask, position_ids, rows)
        if not first:
            assert x.shape[1] > end  # `short` is padded
            repadded = x.clone()
            repadded[0, end:] = 9
            first.extend([logits, model.rows(repadded, attention_mask, position_ids, rows)])
        return logits

    list(generate_batch(spy, [short, long], 2))
    torch.testing.assert_close(first[0][0], alone[0, start:end])
    torch.testing.assert_close(first[1][0], first[0][0])


def test_batch_mask_is_each_sequences_block_mask():
    """Each sequence sees its own block-causal mask; padding is -1 except a padding row's own diagonal.
    (The one-layer tiny model can't notice an earlier block attending to a later one; LLaDA's 20 layers can.)"""
    decs = [Decoder(torch.tensor([list(range(1, n + 1))]), mask_id=MASK_ID, eos_id=EOS_ID, gen_length=8, block_length=8) for n in (3, 20)]
    ends = [d.end for d in decs]
    masks = []

    def spy(x, attention_mask, position_ids, rows):
        masks.append((attention_mask, position_ids))
        return TinyBlockModel().rows(x, attention_mask, position_ids, rows)

    next(generate_batch(spy, decs, 2))
    mask, position_ids = masks[0]
    length = max(ends)
    for r, end in enumerate(ends):
        want = torch.full((length, length), -1)
        want[:end, :end] = block_attention_mask(length // 8, 8, torch.device("cpu"))[0, 0, :end, :end].long()
        want[range(end, length), range(end, length)] = 1
        assert torch.equal(mask[r, 0].long(), want)
        assert position_ids[r, :end].tolist() == list(range(end)) and not position_ids[r, end:].any()


def test_batch_size_must_be_positive():
    with pytest.raises(ValueError):
        next(generate_batch(TinyBlockModel().rows, [], 0))
