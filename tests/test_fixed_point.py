"""Keyed fixed-point watermark, its masked-set variant and the match detector (dlmcw.fixed_point)."""

import math

import numpy as np
import pytest
import torch
from conftest import EOS_ID, MASK_ID, VOCAB, TinyBlockModel

from dlmcw import capacity
from dlmcw.detectors import match_p
from dlmcw.fixed_point import FixedPoint
from dlmcw.sampler import block_attention_mask, generate, self_correct

N_PROMPT, BLOCK = 10, 8


@pytest.fixture(scope="module")
def answer():
    """A native answer of the tiny model, laid out as the decoder leaves it."""
    model = TinyBlockModel()
    prompt = torch.arange(1, N_PROMPT + 1)[None]
    gen = generate(model, prompt, mask_id=MASK_ID, eos_id=EOS_ID, gen_length=24, block_length=BLOCK)
    return model, capacity.full_sequence(prompt, gen.tokens, gen.hit_eos, EOS_ID, BLOCK), len(gen.tokens)


def make(rows_fn, x, n, **kw) -> FixedPoint:
    return FixedPoint(rows_fn, len(x), N_PROMPT, n, vocab_size=VOCAB, mask_id=MASK_ID, eos_id=EOS_ID,
                      block_length=BLOCK, **kw)


def copying(model: TinyBlockModel, bias: float):
    """The tiny model, but a visible token raises its own logit by `bias`, as an edit head keeps a token it
    agrees with. Without this the random model has no k1 fixed point (see below)."""
    def rows_fn(seq, attn, pos, rows):
        tok = seq.gather(1, rows)
        return model.rows(seq, attn, pos, rows) + bias * torch.nn.functional.one_hot(tok, VOCAB) * (tok != MASK_ID)[..., None]
    return rows_fn


def assert_matched_everywhere(fp: FixedPoint, x0: torch.Tensor, x: torch.Tensor, key: bytes):
    n = fp.n_tokens
    assert torch.equal(x[:N_PROMPT], x0[:N_PROMPT]) and torch.equal(x[N_PROMPT + n :], x0[N_PROMPT + n :])
    assert not torch.isin(x[N_PROMPT : N_PROMPT + n], torch.tensor([EOS_ID, MASK_ID])).any()
    for rows in fp.classes:  # x = T(x) on every class
        assert torch.equal(fp._t(x, rows, fp.noise(key)), x[rows])
    marks = fp.detect(x, [key])
    free = marks.free
    assert free.any() and marks.matched[0][free].all()
    assert match_p(marks.q[free], marks.matched[0][free], np.random.default_rng(0)) == pytest.approx(np.prod(marks.q[free]))


def test_masked_set_is_filled_once_and_replayed_exactly(answer):
    """Only answer positions 0, 2, ... change; the second sweep changes nothing because the input is the same."""
    model, x0, n = answer
    fp = make(model.rows, x0, n, pass_="masked")
    odd = torch.arange(N_PROMPT + 1, N_PROMPT + n, 2)
    for k in range(4):
        key = f"key-{k}".encode()
        x, sweeps, converged = fp.watermark(x0, key)
        assert (sweeps, converged) == (2, True) and not torch.equal(x, x0) and torch.equal(x[odd], x0[odd])
        assert_matched_everywhere(fp, x0, x, key)
        assert list(fp.detect(x, [key]).positions) == list(range(0, n, 2))


@pytest.mark.parametrize("tau", [1.0, 1.3])
def test_k2_watermark_reaches_a_fixed_point_the_detector_matches(answer, tau):
    model, x0, n = answer
    fp = make(model.rows, x0, n, pass_="k2", tau=tau)
    for k in range(4):
        key = f"key-{k}".encode()
        x, sweeps, converged = fp.watermark(x0, key)
        assert converged and sweeps <= 4 and not torch.equal(x, x0)
        assert_matched_everywhere(fp, x0, x, key)


def test_k1_watermark_converges_when_the_model_keeps_its_own_token(answer):
    model, x0, n = answer
    fp = make(copying(model, 6.0), x0, n, pass_="k1")
    for k in range(4):
        key = f"key-{k}".encode()
        x, _, converged = fp.watermark(x0, key)
        assert converged
        assert_matched_everywhere(fp, x0, x, key)


def test_k1_watermark_stops_unconverged_without_a_fixed_point(answer):
    model, x0, n = answer
    x, sweeps, converged = make(model.rows, x0, n, pass_="k1").watermark(x0, b"key-0", max_sweeps=5)
    assert (sweeps, converged) == (5, False)


@pytest.mark.parametrize("pass_", ["masked", "k1", "k2"])
def test_watermark_updates_one_class_at_a_time(answer, pass_):
    """Gauss-Seidel: each pass reads the text as last updated, with its class masked (k2, masked) or not (k1),
    and only its class changes."""
    model, x0, n = answer
    calls = []

    def spy(seq, attn, pos, rows):
        calls.append((seq[0].clone(), rows[0]))
        return model.rows(seq, attn, pos, rows)

    x, sweeps, _ = make(spy, x0, n, pass_=pass_).watermark(x0, b"key-0", max_sweeps=3)
    answer_rows = torch.arange(N_PROMPT, N_PROMPT + n)
    classes = [answer_rows[0::2]] if pass_ == "masked" else [answer_rows[0::2], answer_rows[1::2]]
    assert [r.tolist() for _, r in calls] == [c.tolist() for c in classes] * sweeps
    replay, text = make(model.rows, x0, n, pass_=pass_), x0.clone()
    noise = replay.noise(b"key-0")
    for seq, rows in calls:
        want = text.clone()
        if pass_ != "k1":
            want[rows] = MASK_ID
        assert torch.equal(seq, want)
        text[rows] = replay._t(text, rows, noise)
    assert torch.equal(text, x)


@pytest.mark.parametrize("pass_", ["masked", "k1", "k2"])
def test_null_matches_are_independent_bernoulli_q(answer, pass_):
    """Theorem 1: on a text that does not depend on the key, m_i ~ Bernoulli(q~_i(x_i)) independently. Over
    2000 keys every position matches at rate q, the match count has variance sum q (1 - q), and the match
    test's p-value is at most alpha with probability at most alpha."""
    model, x0, n = answer
    marks = make(model.rows, x0, n, pass_=pass_).detect(x0, [f"null-{k}".encode() for k in range(2000)])
    assert list(marks.positions) == list(range(0, n, 2) if pass_ == "masked" else range(n))
    q, m = marks.q[marks.free], marks.matched[:, marks.free]
    assert len(q) >= 10
    assert np.abs(m.mean(axis=0) - q).max() <= 4 * math.sqrt(0.25 / 2000)
    assert m.sum(axis=1).var() == pytest.approx((q * (1 - q)).sum(), rel=0.15)
    p = np.array([match_p(q, row, np.random.default_rng(i), n=2000) for i, row in enumerate(m[:400])])
    assert (p <= 0.05).mean() <= 0.05 + 3 * math.sqrt(0.05 * 0.95 / 400)


@pytest.mark.parametrize("pass_", ["k1", "k2"])
def test_detector_q_agrees_with_the_capacity_audit(answer, pass_):
    """With EOS out of reach, the positions that carry the mark and q~(x_i) there are the audit's."""
    model, x0, n = answer

    def no_eos(seq, attn, pos, rows):
        logits = model.rows(seq, attn, pos, rows)
        logits[..., EOS_ID] = -1e4
        return logits

    spots = capacity.answer_stats(no_eos, x0, N_PROMPT, n, MASK_ID, BLOCK)[pass_]["spots"]
    for tau in (1.0, 1.3):
        free, _ = capacity.watermark_spots(spots, tau, None, 1e-3)
        expected = sorted(q[xi] if xi >= 0 else 0.0 for q, xi in free)
        marks = make(no_eos, x0, n, pass_=pass_, tau=tau).detect(x0, [b"key"])
        assert sorted(marks.q[marks.free]) == pytest.approx(expected, abs=2e-6)


@pytest.mark.parametrize("pass_", ["k1", "k2"])
def test_min_prob_zero_keeps_every_token_as_the_generator_does(answer, pass_):
    """The match detector for standard Gumbel output: q~ is the model's own softmax (EOS and mask excluded), at
    every answer position, read as it is (k1) or with its class of every second position masked (k2)."""
    model, x0, n = answer
    marks = make(model.rows, x0, n, pass_=pass_, min_prob=0.0).detect(x0, [b"key"])
    attn = block_attention_mask(len(x0) // BLOCK, BLOCK, x0.device)
    probs = torch.zeros(n, VOCAB)
    for r in [None] if pass_ == "k1" else [0, 1]:
        seq, rows = x0.clone(), torch.arange(n) if r is None else torch.arange(r, n, 2)
        if r is not None:
            seq[N_PROMPT + rows] = MASK_ID
        with torch.no_grad():
            logits = model(seq[None], attn, torch.arange(len(x0))[None])[0, N_PROMPT + rows]
        logits[:, [MASK_ID, EOS_ID]] = -torch.inf
        probs[rows] = torch.softmax(logits, dim=-1)
    assert list(marks.positions) == list(range(n)) and marks.free.all()
    assert marks.q == pytest.approx(probs.gather(-1, x0[N_PROMPT : N_PROMPT + n, None])[:, 0].double().numpy(), rel=1e-5)
    entropy = -(probs * probs.log()).nan_to_num().sum(-1).double().numpy()
    assert marks.entropy == pytest.approx(entropy, rel=1e-4)


def test_k1_match_detector_replays_a_watermark_aware_editor():
    """Scope "all" with an editor that rewrites any differing keyed proposal: a block ends when a pass
    proposes no edit, and with block-causal attention the k1 pass over the final text reads each block as
    that last pass did. So the final text matches T everywhere: the final-context match detector sees the
    generator's own decisions, with the noise aligned by answer position. (The copying model has fixed
    points; the plain random one makes the editor cycle until max_post_steps.)"""
    model, bias = TinyBlockModel(), 6.0

    def forward(x, attn, pos):  # the copying model, in the sampler's call signature
        return model(x, attn, pos) + bias * torch.nn.functional.one_hot(x, VOCAB) * (x != MASK_ID)[..., None]

    prompt = torch.arange(1, N_PROMPT + 1)[None]
    for key in (b"wm", b"wm2", b"wm3"):
        gen = generate(forward, prompt, mask_id=MASK_ID, eos_id=EOS_ID, gen_length=24, block_length=BLOCK,
                       temperature=1.0, key=key, watermark_scope="all", editing_threshold=0.0, max_post_steps=50)
        assert gen.edits and len(gen.tokens) >= 16
        x = capacity.full_sequence(prompt, gen.tokens, gen.hit_eos, EOS_ID, BLOCK)
        others = [f"other-{j}".encode() for j in range(20)]
        marks = make(copying(model, bias), x, len(gen.tokens), pass_="k1", min_prob=0.0).detect(x, [key] + others)
        assert marks.matched[0].all() and np.prod(marks.q) < 1e-4  # by chance with probability prod q
        assert not marks.matched[1:].all(axis=1).any()


@pytest.mark.parametrize("pass_", ["k1", "k2"])
def test_only_positions_with_two_real_candidates_carry_the_mark(answer, pass_):
    """At answer positions 0, 3, 6, ... one token holds all but e^-40 of the mass; at 1, 4, 7, ... the model
    rules out every token but one (-inf logits); the rest are the random model's. A ruled-out token is never a
    candidate, even at min_prob=0, and a position with one candidate takes it whatever the key."""
    model, x0, n = answer
    pos = torch.arange(n)
    vocab = torch.arange(VOCAB)

    def peaked(seq, attn, p, rows):
        logits = model.rows(seq, attn, p, rows)
        i = rows - N_PROMPT
        logits = torch.where((i % 3 == 0)[..., None] & (vocab == 5), logits + 40, logits)
        return logits.masked_fill((i % 3 == 1)[..., None] & (vocab != 7), -torch.inf)

    for min_prob, free in ((1e-3, pos % 3 == 2), (0.0, pos % 3 != 1)):
        fp = make(peaked, x0, n, pass_=pass_, min_prob=min_prob)
        assert list(fp.detect(x0, [b"key"]).free) == free.tolist()
        for key in (b"key-1", b"key-2"):
            x = fp.watermark(x0, key)[0][N_PROMPT : N_PROMPT + n]
            assert (x[pos % 3 == 1] == 7).all()
            if min_prob:
                assert (x[pos % 3 == 0] == 5).all()


def test_gate_sets_confident_positions_to_the_top_token(answer):
    model, x0, n = answer
    shut = make(model.rows, x0, n, pass_="k2", gate=1e-9)  # every top probability is above it: no mark
    x1, _, converged = shut.watermark(x0, b"key-1")
    assert converged and torch.equal(x1, shut.watermark(x0, b"key-2")[0])
    assert not shut.detect(x1, [b"key-1"]).free.any()
    same = [make(model.rows, x0, n, pass_="k2", gate=g).watermark(x0, b"key-1")[0] for g in (1.0, None)]
    assert torch.equal(*same)
    with pytest.raises(ValueError):
        make(model.rows, x0, n, gate=0.0)


@pytest.mark.parametrize("pass_", ["masked", "k1", "k2"])
def test_long_answers_are_read_in_chunks_with_the_same_result(answer, pass_, monkeypatch):
    """Chunking only splits which rows a pass returns: every chunk reads the same (masked) input."""
    import dlmcw.fixed_point as fixed_point

    model, x0, n = answer
    whole = make(model.rows, x0, n, pass_=pass_)
    x, _, _ = whole.watermark(x0, b"key-0")
    marks = whole.detect(x, [b"key-0", b"key-1"])
    monkeypatch.setattr(fixed_point, "CHUNK", 5)
    calls = []

    def spy(seq, attn, pos, rows):
        calls.append(len(rows[0]))
        return model.rows(seq, attn, pos, rows)

    chunked = make(spy, x0, n, pass_=pass_)
    assert torch.equal(chunked.watermark(x0, b"key-0")[0], x) and max(calls) == 5
    again = chunked.detect(x, [b"key-0", b"key-1"])
    for field in ("positions", "free", "matched"):
        assert np.array_equal(getattr(again, field), getattr(marks, field))
    for field in ("entropy", "q"):  # a different row count can round float32 matmuls differently (seen on macOS)
        assert np.allclose(getattr(again, field), getattr(marks, field), rtol=1e-5, atol=1e-9)


def test_context_seeds_are_rebuilt_from_the_answer_alone(answer):
    """The masked pass never rewrites a masked position's neighbours, so the detector rebuilds the noise from
    the watermarked answer (also with EOS padding appended), and the answer matches T at every first-of-its-
    context position, with p = prod q~."""
    model, x0, n = answer
    fp = make(model.rows, x0, n, pass_="masked")
    edge = [VOCAB] + x0[N_PROMPT : N_PROMPT + n].tolist() + [VOCAB]
    for key in (b"key-0", b"key-1", b"key-2"):
        noise, ids, first = fp.context_noise(x0, key)
        assert ids == [edge[i] * (VOCAB + 1) + edge[i + 2] for i in range(0, n, 2)]
        assert not noise[1::2].any() and noise[0::2].abs().min() > 0
        x = fp.watermark(x0, key, noise=noise)[0]
        assert not torch.equal(x, x0)
        wide = torch.cat([x, torch.full((BLOCK,), EOS_ID)])
        for again in (fp.context_noise(x, key), make(model.rows, wide, n, pass_="masked").context_noise(wide, key)):
            assert torch.equal(again[0], noise) and again[1] == ids and (again[2] == first).all()
        marks = fp.detect(x, [key], [noise])
        keep = marks.free & first
        assert keep.any() and marks.matched[0][keep].all()
        assert match_p(marks.q[keep], marks.matched[0][keep], np.random.default_rng(0)) == pytest.approx(np.prod(marks.q[keep]))
    with pytest.raises(ValueError):
        make(model.rows, x0, n, pass_="k2").context_noise(x0, b"key")


def test_context_seeded_null_is_exact_once_each_context_counts_once(answer):
    """Theorem 1 with context seeds: distinct contexts get independent noise, so on the native answer (no
    context repeats) m_i ~ Bernoulli(q~_i) independently over 2000 keys. In a text that repeats a context, the
    positions that share it share noise: their matches are correlated (the match count's variance is far
    above sum q (1 - q)), and only the first counts."""
    model, x0, n = answer
    fp = make(model.rows, x0, n, pass_="masked")
    keys = [f"null-{k}".encode() for k in range(2000)]
    seeded = [fp.context_noise(x0, k) for k in keys]
    assert seeded[0][2].all()
    marks = fp.detect(x0, keys, [s[0] for s in seeded])
    q, m = marks.q[marks.free], marks.matched[:, marks.free]
    assert np.abs(m.mean(axis=0) - q).max() <= 4 * math.sqrt(0.25 / 2000)
    assert m.sum(axis=1).var() == pytest.approx((q * (1 - q)).sum(), rel=0.15)
    p = np.array([match_p(q, row, np.random.default_rng(i), n=2000) for i, row in enumerate(m[:400])])
    assert (p <= 0.05).mean() <= 0.05 + 3 * math.sqrt(0.05 * 0.95 / 400)

    repeated = x0.clone()
    repeated[N_PROMPT : N_PROMPT + n] = torch.tensor([3, 4] * (n // 2) + [3] * (n % 2))
    seeded = [fp.context_noise(repeated, k) for k in keys]
    noise, ids, first = seeded[0]
    assert first.tolist() == [True, True] + [False] * (len(ids) - 2)  # (start, 4), then (4, 4) throughout
    assert all(torch.equal(noise[i], noise[2]) for i in range(4, n, 2))
    marks = fp.detect(repeated, keys, [s[0] for s in seeded])
    q, m = marks.q[marks.free], marks.matched[:, marks.free]
    assert m.sum(axis=1).var() > 2 * (q * (1 - q)).sum()


@pytest.mark.parametrize("pass_", ["masked", "k2"])
def test_keep_unmarked_leaves_positions_without_a_mark_alone(answer, pass_):
    """At answer positions 1, 4, 7, ... the model rules out every token but 7, so they carry no mark. A pass sets
    them to 7, or with keep_unmarked leaves the token they have; the rest still matches T for the detector. In
    the masked pass no read sees those positions, so the marks are the very same either way."""
    model, x0, n = answer
    vocab = torch.arange(VOCAB)

    def ruled_out(seq, attn, p, rows):
        logits = model.rows(seq, attn, p, rows)
        return logits.masked_fill(((rows - N_PROMPT) % 3 == 1)[..., None] & (vocab != 7), -torch.inf)

    i = torch.arange(n)
    one = (i % 3 == 1) & ((i % 2 == 0) if pass_ == "masked" else True)  # the ruled-out positions a pass writes
    native = x0[N_PROMPT : N_PROMPT + n]
    assert (native[one] != 7).any()
    top, keep = make(ruled_out, x0, n, pass_=pass_), make(ruled_out, x0, n, pass_=pass_, keep_unmarked=True)
    for key in (b"key-1", b"key-2"):
        x_top, (x_keep, _, converged) = top.watermark(x0, key)[0], keep.watermark(x0, key)
        assert converged
        assert (x_top[N_PROMPT : N_PROMPT + n][one] == 7).all()
        assert torch.equal(x_keep[N_PROMPT : N_PROMPT + n][one], native[one])
        marks = keep.detect(x_keep, [key])
        assert not marks.free[one.numpy()[marks.positions]].any()
        assert marks.free.any() and marks.matched[0][marks.free].all()
        if pass_ == "masked":
            other = top.detect(x_top, [key])
            assert np.array_equal(other.free, marks.free)
            assert np.array_equal(other.q[marks.free], marks.q[marks.free])
            assert other.matched[0][marks.free].all()


def test_gated_k1_watermark_leaves_the_editor_nothing_to_change(answer):
    """With the gate at the editing threshold, a converged k1 watermark is a fixed point of LLaDA's editor: the
    marks sit where the top probability is at most the threshold, which the editor never overrules, and every
    other position holds the top token, which is what the editor would write. So editing changes nothing and
    the detector still matches every mark. An ungated (k2) watermark does get edited."""
    model, x0, n = answer
    rows_fn = copying(model, 5.0)  # the copying model has k1 fixed points
    gated, plain = make(rows_fn, x0, n, pass_="k1", gate=0.5), make(rows_fn, x0, n, pass_="k2")
    edit = dict(mask_id=MASK_ID, eos_id=EOS_ID, block_length=BLOCK, editing_threshold=0.5)
    plain_edits = 0
    for k in range(4):
        key = f"key-{k}".encode()
        x, _, converged = gated.watermark(x0, key)
        assert converged and not torch.equal(x, x0)
        edited, edits, _, _ = self_correct(rows_fn, x, N_PROMPT, n, **edit)
        assert edits == 0 and torch.equal(edited, x)
        marks = gated.detect(x, [key])
        assert marks.free.any() and marks.matched[0][marks.free].all()
        plain_edits += self_correct(rows_fn, plain.watermark(x0, key)[0], N_PROMPT, n, **edit)[1]
    assert plain_edits > 0
