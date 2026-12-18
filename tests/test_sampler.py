import pytest
import torch

from conftest import EOS_ID, MASK_ID, VOCAB
from dlmcw.sampler import block_attention_mask, generate
from dlmcw.watermark import score_tokens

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


def test_keyed_token_is_an_exact_sample_when_committed():
    """Slot 1 is 75/25 between tokens 1 and 2 while slot 0 is masked, and 90/10 once slot 0 is filled.

    Both slots clear the 0.7 threshold on the first pass, so slot 1 must be a 75/25 draw. Gating on the
    keyed token's own probability would hold back the 25% whose noise picks token 2 and re-decide them
    under the 90/10 distribution with the same noise, giving token 2 only 10% of the time.
    """
    vocab, mask_id, eos_id = 8, 6, 7

    def two_slot_model(x, attention_mask, position_ids):
        logits = torch.full((1, x.shape[1], vocab), -30.0)
        logits[0, 2, 0] = 0.0  # slot 0: token 0, p ~ 1
        q = [0.75, 0.25] if x[0, 2] == mask_id else [0.9, 0.1]
        logits[0, 3, 1], logits[0, 3, 2] = torch.tensor(q).log()
        return logits

    n = 4000
    twos = 0
    for i in range(n):
        out = generate(two_slot_model, torch.tensor([[3, 4]]), mask_id=mask_id, eos_id=eos_id, gen_length=2,
                       block_length=2, editing_threshold=None, temperature=1.0, key=f"k{i}".encode())
        assert out.tokens[0] == 0 and out.n_forward == 1
        twos += out.tokens[1] == 2
    assert abs(twos / n - 0.25) < 4 * (0.25 * 0.75 / n) ** 0.5
