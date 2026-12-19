import pytest
import torch

from conftest import EOS_ID, MASK_ID, VOCAB
from dlmcw.kgw import green_lists
from dlmcw.sampler import Decoder, block_attention_mask, generate, self_correct
from dlmcw.watermark import gumbel_noise, score_tokens

KEY = b"sampler-key"


def run(model, prompt, **kw):
    settings = dict(mask_id=MASK_ID, eos_id=EOS_ID, gen_length=48, block_length=16, threshold=0.7)
    return generate(model, prompt, **{**settings, **kw})


def test_block_mask_is_block_causal():
    m = block_attention_mask(3, 2, torch.device("cpu"))[0, 0]
    assert m.shape == (6, 6)
    assert m[0, 1] == 1 and m[1, 2] == 0 and m[5, 0] == 1


def test_greedy_without_editing_fills_every_position(tiny_model, prompt):
    out = run(tiny_model, prompt, editing_threshold=None)
    assert MASK_ID not in out.tokens
    assert out.edits == []
    assert out.n_forward > 0
    assert out.tokens == run(tiny_model, prompt, editing_threshold=None).tokens


def test_editing_on_records_edits_that_match_the_output(tiny_model, prompt):
    out = run(tiny_model, prompt, editing_threshold=0.0)
    assert out.edits, "a random model changes its mind, so edits should occur"
    last = {}
    for e in out.edits:
        last[e.position] = e.new
    for pos, tok in last.items():
        if pos < len(out.tokens):
            assert out.tokens[pos] == tok


def test_editing_threshold_one_matches_editing_off(tiny_model, prompt):
    # No probability exceeds 1, so the reference loop with threshold 1.0 is editing off.
    off = run(tiny_model, prompt, editing_threshold=None)
    never = run(tiny_model, prompt, editing_threshold=1.0)
    assert off.tokens == never.tokens and never.edits == []


@pytest.mark.parametrize("editing_threshold", [None, 0.5])
def test_watermarked_generation_is_detected(tiny_model, prompt, editing_threshold):
    out = run(tiny_model, prompt, temperature=1.0, key=KEY, editing_threshold=editing_threshold, gen_length=96)
    assert out.tokens == run(tiny_model, prompt, temperature=1.0, key=KEY,
                             editing_threshold=editing_threshold, gen_length=96).tokens
    assert len(out.tokens) > 20
    assert score_tokens(out.tokens, KEY, VOCAB).p_value < 1e-4
    assert score_tokens(out.tokens, b"other-key", VOCAB).p_value > 1e-4


@pytest.mark.parametrize(
    "bad",
    [
        dict(temperature=1.0),  # stochastic needs a key or a seed
        dict(temperature=1.0, key=KEY, seed=0),  # not both
        dict(key=KEY),  # greedy takes neither
        dict(seed=0),
        dict(max_post_steps=-1),  # would return unresolved masks without a forward pass
        dict(block_length=0),
        dict(threshold=1.5),
        dict(editing_threshold=-0.1),
        dict(temperature=float("nan"), seed=0),
        dict(eos_id=MASK_ID),
    ],
)
def test_invalid_arguments_are_rejected(tiny_model, prompt, bad):
    with pytest.raises(ValueError):
        run(tiny_model, prompt, **bad)


def test_prompt_with_mask_token_is_rejected(tiny_model):
    with pytest.raises(ValueError):
        run(tiny_model, torch.tensor([[1, MASK_ID, 3]]))


def test_mask_token_is_never_proposed(tiny_model, prompt):
    def mask_loving_model(x, attention_mask, position_ids):
        logits = tiny_model(x, attention_mask, position_ids)
        logits[..., MASK_ID] = 1e4  # the model's favourite token is the mask
        return logits

    for kw in [dict(), dict(temperature=1.0, key=KEY), dict(temperature=1.0, seed=0)]:
        out = run(mask_loving_model, prompt, editing_threshold=0.0, **kw)
        assert MASK_ID not in out.tokens and (out.hit_eos or len(out.tokens) == 48)


def test_native_sampling_is_seeded_and_differs_from_keyed(tiny_model, prompt):
    a = run(tiny_model, prompt, temperature=1.0, seed=1, gen_length=96).tokens
    assert a == run(tiny_model, prompt, temperature=1.0, seed=1, gen_length=96).tokens
    assert a != run(tiny_model, prompt, temperature=1.0, seed=2, gen_length=96).tokens
    assert score_tokens(a, KEY, VOCAB).p_value > 1e-4  # not watermarked


def test_edit_records_are_consistent(tiny_model, prompt):
    out = run(tiny_model, prompt, temperature=1.0, key=KEY, editing_threshold=0.2, gen_length=96)
    assert out.edits
    for e in out.edits:
        assert e.old != e.new and MASK_ID not in (e.old, e.new)
        assert 0 <= e.old_probability <= 1 and 0.2 < e.new_probability <= 1
        assert 0 <= e.entropy <= torch.log(torch.tensor(float(VOCAB))) + 1e-4
    visible = out.visible_edits
    assert all(0 <= e.position < len(out.tokens) for e in visible)
    assert set(visible) <= set(out.edits)


def test_eos_stops_generation(tiny_model, prompt):
    def eos_model(x, attention_mask, position_ids):
        logits = tiny_model(x, attention_mask, position_ids)
        logits[..., EOS_ID] = 1e4
        return logits

    out = run(eos_model, prompt, editing_threshold=None)
    assert out.hit_eos and out.tokens == []
    assert out.n_forward == 1  # one confident pass fills the first block with EOS


def test_keyed_commit_order_does_not_depend_on_the_key(tiny_model, prompt):
    def masks_seen(key):
        seen = []

        def recording_model(x, attention_mask, position_ids):
            seen.append((x[0] == MASK_ID).clone())
            return tiny_model(x, attention_mask, position_ids)

        run(recording_model, prompt, temperature=1.0, key=key, editing_threshold=None, gen_length=16)
        return seen

    # Before any keyed token is fed back, the positions chosen for the first commit are the same for every key.
    first = [masks_seen(k)[1] for k in (b"a", b"b", b"c", b"d")]
    assert all(torch.equal(first[0], m) for m in first[1:])



VOCAB8, MASK8, EOS8 = 8, 6, 7


def two_slot(q_masked, q_filled):
    """Generated slot 0 is token 0 (p ~ 1). Slot 1 is 1-vs-2 with probabilities q_masked while slot 1 is
    still masked and q_filled once it holds a token (only seen by edits)."""

    def model(x, attention_mask, position_ids):
        logits = torch.full((1, x.shape[1], VOCAB8), -30.0)
        logits[0, 2, 0] = 0.0
        q = q_masked if x[0, 3] == MASK8 else q_filled
        logits[0, 3, 1], logits[0, 3, 2] = torch.tensor(q).log()
        return logits

    return model


def run_two_slot(model, key, editing_threshold=None, **kw):
    return generate(model, torch.tensor([[3, 4]]), mask_id=MASK8, eos_id=EOS8, gen_length=2, block_length=2,
                    editing_threshold=editing_threshold, temperature=1.0, key=key, **kw)


def test_keyed_threshold_commits_write_the_top_token():
    model = two_slot([0.75, 0.25], [0.75, 0.25])
    for i in range(200):
        out = run_two_slot(model, f"k{i}".encode())
        assert out.tokens == [0, 1] and out.n_forward == 1  # both slots clear 0.7 on the first pass


def test_keyed_fallback_token_is_an_exact_sample():
    """Slot 1 never clears the threshold, so it is a fallback commit: a keyed draw that should be 2 w.p. 0.4."""
    model = two_slot([0.6, 0.4], [0.6, 0.4])
    n = 4000
    twos = sum(run_two_slot(model, f"k{i}".encode()).tokens[1] == 2 for i in range(n))
    assert abs(twos / n - 0.4) < 4 * (0.4 * 0.6 / n) ** 0.5


def test_keyed_edits_are_the_greedy_ones():
    """Once filled, slot 1 is 90/10 for token 1, so editing must turn every keyed 2 into 1, whatever the key."""
    model = two_slot([0.6, 0.4], [0.9, 0.1])
    edited = 0
    for i in range(300):
        key = f"k{i}".encode()
        drawn = run_two_slot(model, key).tokens[1]
        out = run_two_slot(model, key, editing_threshold=0.5)
        assert out.tokens == [0, 1]
        assert [(e.position, e.old, e.new) for e in out.edits] == ([(1, 2, 1)] if drawn == 2 else [])
        edited += drawn == 2
    assert 80 < edited < 160  # about 40% of 300 keys drew token 2


def test_gumbel_scope_all_gates_commits_on_the_keyed_token():
    """Published Gumbel rule: a slot is committed when its keyed token is confident, so a keyed 2 (p 0.25)
    waits a pass and is then forced in by the fallback, while scope "fallback" writes the top token 1."""
    model = two_slot([0.75, 0.25], [0.75, 0.25])
    for i in range(200):
        key = f"k{i}".encode()
        keyed = int((torch.tensor([0.75, 0.25]).log() + gumbel_noise(key, [1], VOCAB8)[0, 1:3]).argmax()) + 1
        out = generate(model, torch.tensor([[3, 4]]), mask_id=MASK8, eos_id=EOS8, gen_length=2, block_length=2,
                       editing_threshold=None, temperature=1.0, key=key, watermark_scope="all")
        assert out.tokens == [0, keyed] and out.n_forward == (1 if keyed == 1 else 2)
        assert run_two_slot(model, key).tokens == [0, 1]


@pytest.mark.parametrize("threshold", [0.7, 1.0])
@pytest.mark.parametrize("watermark", [dict(temperature=1.0, key=KEY), dict(kgw_key=KEY, kgw_scheme="prev"),
                                       dict(kgw_key=KEY, kgw_scheme="position")])
def test_scope_commit_without_editing_is_scope_all(tiny_model, prompt, threshold, watermark):
    a, c = (run(tiny_model, prompt, editing_threshold=None, threshold=threshold, watermark_scope=scope, **watermark)
            for scope in ("all", "commit"))
    assert a.tokens == c.tokens and a.n_forward == c.n_forward


def test_scope_commit_editor_ignores_the_gumbel_key():
    """Slot 1 is a 60/40 fallback commit, so it holds the keyed token. The watermark-aware editor ("all")
    keeps a keyed 2, because the same noise on the same distribution still picks 2; the blind editor
    ("commit") turns it into the model's own top token 1 (p 0.6 > 0.5)."""
    model = two_slot([0.6, 0.4], [0.6, 0.4])
    reverted = 0
    for i in range(300):
        key = f"k{i}".encode()
        aware, blind = (run_two_slot(model, key, editing_threshold=0.5, watermark_scope=s) for s in ("all", "commit"))
        keyed = aware.tokens[1]
        assert aware.edits == [] and blind.tokens == [0, 1]
        assert [(e.position, e.old, e.new) for e in blind.edits] == ([(1, 2, 1)] if keyed == 2 else [])
        reverted += keyed == 2
    assert 80 < reverted < 160  # about 40% of 300 keys drew token 2


def test_scope_commit_editor_ignores_the_green_list():
    """Slot 1 is 60/40 for token 1. Where the green list (delta 2) has 2 green and 1 red, the biased proposal
    is 2 at p 0.83, so both scopes commit 2 on the first pass; the aware editor ("all") keeps it and the
    blind editor ("commit") turns it into the model's own top token 1."""
    model = two_slot([0.6, 0.4], [0.6, 0.4])
    swapped = 0
    for i in range(300):
        key = f"k{i}".encode()
        green = green_lists(key, [1], VOCAB8, 0.25)[0]
        to_two = bool(green[2] and not green[1])
        aware, blind = (generate(model, torch.tensor([[3, 4]]), mask_id=MASK8, eos_id=EOS8, gen_length=2,
                                 block_length=2, kgw_key=key, kgw_scheme="position", watermark_scope=s)
                        for s in ("all", "commit"))
        assert aware.tokens == [0, 2 if to_two else 1] and aware.edits == [] and blind.tokens == [0, 1]
        assert [(e.position, e.old, e.new) for e in blind.edits] == ([(1, 2, 1)] if to_two else [])
        swapped += to_two
    assert 30 < swapped < 85  # about 0.25 * 0.75 of 300 keys


@pytest.mark.parametrize("settings", [
    dict(),  # greedy
    dict(editing_threshold=0.0, max_post_steps=3),  # greedy, edits nearly every pass
    dict(temperature=1.0, seed=3),
    dict(temperature=1.0, key=b"wm"),  # scope fallback
    dict(temperature=1.0, key=b"wm", watermark_scope="all"),
    dict(temperature=1.0, key=b"wm", watermark_scope="all", editing_threshold=0.0, max_post_steps=3),
    dict(temperature=1.0, key=b"wm", watermark_scope="commit", editing_threshold=0.0, max_post_steps=3),
])
def test_token_probs_replay_each_tokens_last_write(tiny_model, prompt, settings):
    """Drive the decoder pass by pass and re-derive, for every token, the probability it had in the pass that
    last wrote it (no KGW bias here, so every decision uses softmax(logits / T)), and whether that write was a
    keyed decision: every write in scope "all", commits in "commit", fallback commits in "fallback". A keyed
    token is the Gumbel argmax of that pass, which is what an oracle detector relies on."""
    temperature, key, scope = settings.get("temperature", 0.0), settings.get("key"), settings.get("watermark_scope", "fallback")
    dec = Decoder(prompt, mask_id=MASK_ID, eos_id=EOS_ID, gen_length=40, block_length=8, **settings)
    attn, pos = block_attention_mask(dec.num_blocks, 8, prompt.device), torch.arange(len(dec.x))[None]
    noise = gumbel_noise(key, list(range(len(dec.x))), VOCAB) if key else None
    want_p, want_keyed, n_edits = {}, {}, 0
    while not dec.done:
        start, end = dec.start, dec.end
        before = dec.x[start:end].clone()
        with torch.no_grad():
            logits = tiny_model(dec.x[None, :end], attn[:, :, :end, :end], pos[:, :end])[0, start:end]
        dec.step(logits)
        scaled = logits.index_fill(-1, torch.tensor([MASK_ID]), -torch.inf) / (temperature or 1.0)
        probs = torch.softmax(scaled, dim=-1)
        active = before == MASK_ID
        fallback = bool(active.any()) and not bool((probs.max(-1).values[active] > settings.get("threshold", 0.7)).any())
        for i in (dec.x[start:end] != before).nonzero()[:, 0].tolist():
            a, tok = start + i, int(dec.x[start + i])
            want_p[a] = float(probs[i, tok])
            committed = bool(active[i])
            n_edits += not committed
            want_keyed[a] = key is not None and (scope == "all" or (committed and (scope == "commit" or fallback)))
            if want_keyed[a]:
                assert int((scaled[i] + noise[a - prompt.shape[1]]).argmax()) == tok
    gen = dec.result()
    n = prompt.shape[1]
    assert len(gen.token_probs) == len(gen.token_keyed) == len(gen.tokens) > 0
    assert gen.token_probs == pytest.approx([want_p[n + j] for j in range(len(gen.tokens))], rel=1e-6)
    assert gen.token_keyed == [want_keyed[n + j] for j in range(len(gen.tokens))]
    assert any(gen.token_keyed) == (key is not None)
    if settings.get("editing_threshold") == 0.0:
        assert n_edits > 0  # the edit path was exercised


def test_self_correct_finds_nothing_to_fix_in_a_decoded_answer(tiny_model, prompt):
    """A block ends when an editing pass changes nothing, and with block-causal attention later blocks never
    change what that pass read. So the editor run again over the decoder's final state edits nothing and reads
    each answer block once."""
    dec = Decoder(prompt, mask_id=MASK_ID, eos_id=EOS_ID, gen_length=48, block_length=16, editing_threshold=0.5)
    attn = block_attention_mask(dec.num_blocks, 16, prompt.device)
    position_ids = torch.arange(len(dec.x))[None]
    with torch.no_grad():
        while not dec.done:
            end = dec.end
            dec.step(tiny_model(dec.x[None, :end], attn[:, :, :end, :end], position_ids[:, :end])[0, dec.start : end])
    gen, x = dec.result(), dec.x[: dec.end]
    assert gen.visible_edits
    n_prompt, n = prompt.shape[1], len(gen.tokens)
    edited, edits, passes, _ = self_correct(tiny_model.rows, x, n_prompt, n, mask_id=MASK_ID, eos_id=EOS_ID,
                                            block_length=16)
    assert edits == 0 and torch.equal(edited, x)
    assert passes == -(-(n_prompt + n) // 16) - n_prompt // 16


def test_self_correct_rewrites_only_confident_answer_tokens(tiny_model):
    """One token holds almost all the mass at each answer position, except at positions 3, 7, ... (uniform, far
    below the threshold), and at position 10 that token is EOS. Block by block, each pass reading blocks 0..b,
    the editor rewrites the confident positions and then makes a pass that changes nothing; the uniform ones
    stay, the EOS proposal is counted but not written, and the prompt and the EOS after the answer stay."""
    n_prompt, block, n = 10, 8, 20
    target = 20 + torch.arange(n) % 5
    target[10] = EOS_ID
    vocab = torch.arange(VOCAB)
    calls = []

    def rows_fn(seq, attn, pos, rows):
        calls.append((seq.shape[1], attn.shape[-1], rows[0].tolist()))
        i = rows - n_prompt
        logits = torch.where(vocab == target[i][..., None], 40.0, tiny_model.rows(seq, attn, pos, rows))
        return logits.masked_fill((i % 4 == 3)[..., None], 0.0)

    x = torch.full((32,), EOS_ID)
    x[:n_prompt] = torch.arange(1, n_prompt + 1)
    x[n_prompt : n_prompt + n] = 30 + torch.arange(n) % 7
    settings = dict(mask_id=MASK_ID, eos_id=EOS_ID, block_length=block)
    edited, edits, passes, eos = self_correct(rows_fn, x, n_prompt, n, **settings)
    i = torch.arange(n)
    sure = (i % 4 != 3) & (i != 10)
    answer, before = edited[n_prompt : n_prompt + n], x[n_prompt : n_prompt + n]
    assert torch.equal(answer[sure], target[sure]) and torch.equal(answer[~sure], before[~sure])
    assert torch.equal(edited[:n_prompt], x[:n_prompt]) and torch.equal(edited[n_prompt + n :], x[n_prompt + n :])
    assert (edits, passes, eos) == (int(sure.sum()), 6, 1)
    assert calls == [(16, 16, list(range(10, 16)))] * 2 + [(24, 24, list(range(16, 24)))] * 2 + [
        (32, 32, list(range(24, 30)))] * 2
    assert torch.equal(self_correct(rows_fn, x, n_prompt, n, **settings, max_post_steps=1)[0], edited)
    untouched = self_correct(rows_fn, x, n_prompt, n, **settings, editing_threshold=1.0)
    assert torch.equal(untouched[0], x) and untouched[1:] == (0, 3, 0)
    with pytest.raises(ValueError):
        self_correct(rows_fn, x[:30], n_prompt, n, **settings)
