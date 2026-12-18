"""Watermark scope "edit": draft without the watermark, then let the key pick among near-ties."""

import pytest
import torch
from conftest import EOS_ID, MASK_ID, VOCAB, TinyBlockModel

from dlmcw.kgw import kgw_score
from dlmcw.sampler import generate
from dlmcw.watermark import gumbel_noise, score_tokens

BASE = dict(mask_id=MASK_ID, eos_id=EOS_ID, gen_length=96, block_length=8)
KEYS = {"gumbel": dict(key=b"wm"), "kgw": dict(kgw_key=b"wm", kgw_scheme="position")}


def prompt(k):
    return torch.tensor([[1 + (5 * k + 3 * i) % 50 for i in range(6)]])


def p_value(kind, tokens, key):
    return score_tokens(tokens, key, VOCAB).p_value if kind == "gumbel" else kgw_score(tokens, key, VOCAB, 0.25).p_value


@pytest.mark.parametrize("kind", ["gumbel", "kgw"])
def test_without_near_ties_the_answer_is_the_unwatermarked_one(kind):
    model = TinyBlockModel()
    for k in range(4):
        clean = generate(model, prompt(k), **BASE)
        marked = generate(model, prompt(k), **BASE, **KEYS[kind], watermark_scope="edit", near_tie=1.0)
        assert marked.tokens == clean.tokens and not marked.swaps
        # the same draft edits; their pass numbers shift by the extra marking passes
        assert [(e.position, e.old, e.new) for e in marked.edits] == [(e.position, e.old, e.new) for e in clean.edits]
        assert marked.n_forward > clean.n_forward


@pytest.mark.parametrize("kind", ["gumbel", "kgw"])
def test_detected_with_its_key_only(kind):
    model = TinyBlockModel()
    for k in range(4):
        out = generate(model, prompt(k), **BASE, **KEYS[kind], watermark_scope="edit", near_tie=0.05)
        assert sum(s.kept for s in out.swaps) >= 10
        assert p_value(kind, out.tokens, b"wm") < 0.01
        assert p_value(kind, out.tokens, b"other key") > 0.01


def test_swaps_are_one_per_position_never_neighbours_never_eos():
    model = TinyBlockModel()
    for k in range(4):
        out = generate(model, prompt(k), **BASE, key=b"wm", watermark_scope="edit", near_tie=0.05)
        positions = [s.position for s in out.swaps]
        assert len(positions) == len(set(positions))
        by_pass = {}
        for s in out.swaps:
            by_pass.setdefault(s.forward, []).append(s.position)
        assert all(b - a >= 2 for ps in by_pass.values() for a, b in zip(sorted(ps), sorted(ps)[1:]))
        assert all(s.new != EOS_ID and s.old != EOS_ID and s.new != s.old for s in out.swaps)
        for s in out.swaps:  # a kept swap's token is in the answer unless a later edit or swap moved it
            if s.kept and s.position < len(out.tokens):
                assert out.tokens[s.position] == s.new


class Coupled:
    """Hand-made model, one block of 4 after a 4-token prompt: position 0 is a near-tie between tokens 10
    and 11, positions 1 and 3 are fixed. mode "free": nothing else depends on position 0. "neighbour":
    position 2 follows it (13 after 10, 14 after 11). "self": in context, 11 at position 0 stops being a
    near-tie (the model now rates it e^-2 times 10)."""

    def __init__(self, mode):
        self.mode = mode

    def __call__(self, x, attention_mask, position_ids):
        logits = torch.full((1, x.shape[1], VOCAB), -20.0)
        swapped = x[0, 4] == 11
        logits[0, 4, 10], logits[0, 4, 11] = 5.0, 3.0 if self.mode == "self" and swapped else 4.9
        logits[0, 5, 12] = 5.0
        logits[0, 6, 14 if self.mode == "neighbour" and swapped else 13] = 5.0
        logits[0, 7, EOS_ID] = 5.0
        return logits


def key_that_prefers_11():
    for k in range(200):
        key = f"k{k}".encode()
        g = gumbel_noise(key, [0], VOCAB)[0]
        if 4.9 + g[11] > 5.0 + g[10]:
            return key
    raise AssertionError


@pytest.mark.parametrize("mode", ["free", "neighbour", "self"])
def test_a_swap_the_model_objects_to_is_undone(mode):
    key = key_that_prefers_11()
    settings = dict(mask_id=MASK_ID, eos_id=EOS_ID, gen_length=4, block_length=4)
    clean = generate(Coupled(mode), torch.tensor([[1, 2, 3, 4]]), **settings)
    assert clean.tokens == [10, 12, 13]
    out = generate(Coupled(mode), torch.tensor([[1, 2, 3, 4]]), **settings, key=key, watermark_scope="edit")
    assert [(s.position, s.old, s.new) for s in out.swaps] == [(0, 10, 11)]
    if mode == "free":
        assert out.swaps[0].kept and out.tokens == [11, 12, 13]
    else:  # the model wants another token changed, or no longer rates the swapped one: keep the draft
        assert not out.swaps[0].kept and out.tokens == clean.tokens


def test_edit_scope_settings_are_checked():
    p = prompt(0)
    with pytest.raises(ValueError):
        generate(TinyBlockModel(), p, **BASE, watermark_scope="edit")  # no key
    with pytest.raises(ValueError):
        generate(TinyBlockModel(), p, **BASE, key=b"k", kgw_key=b"k", watermark_scope="edit")
    with pytest.raises(ValueError):
        generate(TinyBlockModel(), p, **BASE, key=b"k", temperature=1.0, watermark_scope="edit")
    with pytest.raises(ValueError):
        generate(TinyBlockModel(), p, **BASE, key=b"k", editing_threshold=None, watermark_scope="edit")
    with pytest.raises(ValueError):
        generate(TinyBlockModel(), p, **BASE, kgw_key=b"k", kgw_scheme="prev", watermark_scope="edit")
    with pytest.raises(ValueError):
        generate(TinyBlockModel(), p, **BASE, key=b"k", watermark_scope="edit", near_tie=0.0)
    with pytest.raises(ValueError):  # a key on greedy decoding is still refused outside scope "edit"
        generate(TinyBlockModel(), p, **BASE, key=b"k")
