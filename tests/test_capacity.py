"""Capacity audit for the keyed fixed-point watermark (dlmcw.capacity)."""

import math

import numpy as np
import pytest
import torch
from conftest import EOS_ID, MASK_ID, TinyBlockModel

from dlmcw import capacity
from dlmcw.sampler import block_attention_mask, generate


def test_full_sequence_fills_the_answers_block_with_eos():
    prompt = torch.tensor([[1, 2, 3, 4, 5]])
    x = capacity.full_sequence(prompt, list(range(10, 22)), True, EOS_ID, 8)  # 5 + 12 = 17, EOS at 17
    assert len(x) == 24 and x[:5].tolist() == [1, 2, 3, 4, 5] and x[5:17].tolist() == list(range(10, 22))
    assert (x[17:] == EOS_ID).all()
    assert len(capacity.full_sequence(prompt, list(range(10, 21)), False, EOS_ID, 8)) == 16  # no EOS, no fill
    x = capacity.full_sequence(prompt, list(range(10, 21)), True, EOS_ID, 8)  # the EOS opens a new block
    assert len(x) == 24 and (x[16:] == EOS_ID).all()


def logits_from(rows: list[list[float]], vocab: int = 8) -> torch.Tensor:
    """Logits whose softmax over the first len(row) tokens is `row` (the rest of the vocabulary ~0)."""
    out = torch.full((len(rows), vocab), -50.0)
    for i, row in enumerate(rows):
        out[i, : len(row)] = torch.tensor(row).log()
    return out


def test_position_stats_keeps_choices_and_skips_forced_positions():
    logits = logits_from([[1.0], [0.6, 0.4], [1.0], [0.5, 0.3, 0.2]])
    logits[1, 6] = 80.0  # the mask token (6) is never a candidate
    tokens = torch.tensor([0, 1, 3, 0])  # row 2's token 3 is not the model's top token
    entropy, spots = capacity.position_stats(logits, tokens, mask_id=6)
    assert [(j, xi) for j, xi, _ in spots] == [(1, 1), (2, -1), (3, 0)]  # row 0: forced and kept, not stored
    assert spots[0][2] == pytest.approx([0.6, 0.4], abs=1e-6)
    expected = -(0.6 * math.log2(0.6) + 0.4 * math.log2(0.4)) - sum(p * math.log2(p) for p in (0.5, 0.3, 0.2))
    assert entropy == pytest.approx(expected, abs=1e-4)


def test_answer_stats_passes_mask_every_second_position():
    """k1 sees the whole text; k2 masks answer positions 0, 2, ... then 1, 3, ... and asks for those rows."""
    n_prompt, tokens = 5, [9, 8, 7, 6, 5, 4, 3]
    x = capacity.full_sequence(torch.tensor([[1, 2, 3, 4, 5]]), tokens, True, EOS_ID, 8)
    calls = []

    def model(seq, attention_mask, position_ids, rows):
        calls.append(((seq[0] == MASK_ID).nonzero()[:, 0].tolist(), rows[0].tolist()))
        # a two-way choice at absolute positions divisible by 3, else a forced token
        return torch.stack([logits_from([[0.5, 0.5] if a % 3 == 0 else [1.0]], 64)[0] for a in rows[0].tolist()])[None]

    out = capacity.answer_stats(model, x, n_prompt, len(tokens), MASK_ID, 8)
    answer = list(range(n_prompt, n_prompt + len(tokens)))
    assert calls == [([], answer), (answer[0::2], answer[0::2]), (answer[1::2], answer[1::2])]
    free = [j for j in range(len(tokens)) if (n_prompt + j) % 3 == 0]
    for p in ("k1", "k2"):
        assert [j for j, _, probs in out[p]["spots"] if len(probs) == 2] == free
        assert out[p]["entropy_bits"] == pytest.approx(len(free), abs=1e-4)


def test_answer_stats_match_a_direct_forward_pass():
    model = TinyBlockModel()
    prompt = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]])
    gen = generate(model, prompt, mask_id=MASK_ID, eos_id=EOS_ID, gen_length=24, block_length=8)
    x = capacity.full_sequence(prompt, gen.tokens, gen.hit_eos, EOS_ID, 8)
    out = capacity.answer_stats(model.rows, x, 10, len(gen.tokens), MASK_ID, 8)
    attn, pos = block_attention_mask(len(x) // 8, 8, x.device), torch.arange(len(x))[None]
    answer = slice(10, 10 + len(gen.tokens))
    direct = capacity.position_stats(model(x[None], attn, pos)[0, answer], x[answer], MASK_ID)
    assert out["k1"]["entropy_bits"] == pytest.approx(direct[0], rel=1e-5)
    assert [s[:2] for s in out["k1"]["spots"]] == [s[:2] for s in direct[1]] and out["k1"]["spots"]
    masked = x.clone()
    masked[10::2][: (len(gen.tokens) + 1) // 2] = MASK_ID
    half = capacity.position_stats(model(masked[None], attn, pos)[0, answer][0::2], x[answer][0::2], MASK_ID)[1]
    assert [s[:2] for s in out["k2"]["spots"] if s[0] % 2 == 0] == [[2 * j, xi] for j, xi, _ in half]


def test_tempered_keeps_the_top_candidate_and_applies_tau():
    assert capacity.tempered([0.5, 0.3, 0.0005], 1.0, 1e-3) == pytest.approx([0.625, 0.375])
    assert capacity.tempered([0.5, 0.3], 0.5, 1e-3) == pytest.approx([0.25 / 0.34, 0.09 / 0.34])
    assert capacity.tempered([0.0004, 0.0003], 1.0, 1e-3) == pytest.approx([1.0])


def test_watermark_spots_gate_and_forced_changes():
    spots = [[0, 0, [0.6, 0.4]], [1, 1, [0.9, 0.1]], [2, -1, [0.9999]], [3, 1, [0.5, 0.45, 0.0005]]]
    free, forced = capacity.watermark_spots(spots, 1.0, None, 1e-3)
    assert forced == 1 and [xi for _, xi in free] == [0, 1, 1]  # spot 2 has one candidate and the wrong token
    bits, changes = capacity.evidence(free, forced)
    h = lambda *p: -sum(x * math.log2(x) for x in p)  # noqa: E731
    assert bits == pytest.approx(h(0.6, 0.4) + h(0.9, 0.1) + h(0.5 / 0.95, 0.45 / 0.95))
    assert changes == pytest.approx(1 + 0.4 + 0.9 + 0.5 / 0.95)
    free, forced = capacity.watermark_spots(spots, 1.0, 0.5, 1e-3)  # only spot 3 has max q <= 0.5
    assert forced == 2 and len(free) == 1  # spots 1 and 2 are set to their top token


def test_three_choice_toy_matches_exact_rates():
    """Three 70/30 choices per answer, the native answer greedy. A perfect fixed point has surprisal 3.61 nats
    w.p. 0.3^3 and at most 2.77 otherwise, so 'any text' detects 2.7% at 5% FPR and none at 1%. The native
    answer's Lambda is at most 1.07 (all three matched), so the native-null rule flags every fixed point with
    a non-top token: 1 - 0.7^3. Pooling 3 answers (9 choices) needs 2 non-top tokens: 1 - 0.7^9 - 9*0.3*0.7^8."""
    rng = np.random.default_rng(0)
    free = [(np.array([0.7, 0.3]), 0)] * 3
    sims = [capacity.simulate(free, 1e-3, 20000, rng) for _ in range(5)]
    lam1, lam0 = [s[0] for s in sims], [s[1] for s in sims]
    one5, one1 = (capacity.detection(lam1, lam0, a, 1, rng) for a in (0.05, 0.01))
    assert one5["any text"] == pytest.approx(0.027, abs=0.003) and one1["any text"] == 0.0
    assert one5["native null"] == pytest.approx(1 - 0.7**3, abs=0.01) == one1["native null"]
    pooled = capacity.detection(lam1, lam0, 0.01, 3, rng)
    assert pooled["any text"] == pytest.approx(1 - 0.7**9 - 9 * 0.3 * 0.7**8, abs=0.01)
    assert math.isnan(capacity.detection(lam1[:2], lam0[:2], 0.01, 3, rng)["any text"])


def test_any_text_rule_controls_false_positives():
    """Lambda of an unwatermarked text is a log e-value: it reaches log(1/alpha) with probability <= alpha."""
    rng = np.random.default_rng(1)
    for _ in range(5):
        free = []
        for _ in range(rng.integers(1, 30)):
            q = rng.dirichlet(np.full(rng.integers(2, 6), 0.5))
            free.append((q, int(rng.integers(-1, len(q)))))
        _, lam0 = capacity.simulate(free, 1e-3, 100000, rng)
        for alpha in (0.05, 0.01):
            assert (lam0 >= math.log(1 / alpha)).mean() <= alpha + 3 * math.sqrt(alpha / 100000)
