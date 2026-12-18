"""End-to-end smoke test of LLaDA2.1-mini on a few GSM8K questions (Mac MPS, or any device).

For each question it runs:
  reference  the model's own generate (greedy, quality settings, editing on, its 0/1 mask)
  hf_mask    our sampler, greedy, editing on, same 0/1 mask   -> must equal `reference` token for token
  clean_off  our sampler, greedy, editing off  (these four use a real block-causal mask)
  clean_on   our sampler, greedy, editing on
  native_*   temperature 1, fresh multinomial noise every step (seeded), editing off / on
  ctrl_*     temperature 1, keyed Gumbel noise with a control key, editing off / on
  wm_*       temperature 1, keyed Gumbel noise with the detection key, editing off / on
and reports correctness, edit counts (visible in the answer / all), repeated words (garbling),
watermark p-values with the detection key, and seconds per forward pass. The JSON keeps token ids and
every edit's probabilities and entropy for offline analysis.

  python scripts/smoke.py --n 5 --out runs/smoke.json
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import astuple
from pathlib import Path

import torch

from dlmcw.gsm8k import PROMPT_SUFFIX, is_correct, load_test
from dlmcw.llada import MODEL_ID, QUALITY, LLaDA21
from dlmcw.quality import repeated_words
from dlmcw.sampler import block_attention_mask
from dlmcw.watermark import score_tokens

EXPECTED_MASK_ID, EXPECTED_EOS_ID = 156895, 156892


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def block_causal_check(llada: LLaDA21, prompt: torch.Tensor, hf_mask: bool) -> dict:
    """How much the prompt block's logits move when only a later block changes (0 if block-causal).

    `floor` is the bf16 noise floor: the same prompt block computed with and without the later blocks
    present. With a working mask those carry the same information, so any difference is numerics
    (kernel tiling, MoE batching). A leak well above the floor means the mask is not blocking.
    """
    b = QUALITY["block_length"]
    n = -(-prompt.shape[1] // b) * b + b
    x = torch.full((1, n), llada.mask_id, dtype=torch.long, device=llada.device)
    x[:, : prompt.shape[1]] = prompt
    attn = block_attention_mask(n // b, b, llada.device)
    pos = torch.arange(n, device=llada.device)[None]
    with torch.no_grad():
        full = llada.forward(x, attn, pos, hf_mask=hf_mask)[0, :b].float()
        alone = llada.forward(x[:, :b], attn[:, :, :b, :b], pos[:, :b], hf_mask=hf_mask)[0, :b].float()
        x[:, -b:] = 1000  # change only the last block
        changed = llada.forward(x, attn, pos, hf_mask=hf_mask)[0, :b].float()
    return {
        "leak": (full - changed).abs().max().item(),
        "floor": (full - alone).abs().max().item(),
        "leak_prob": (full.softmax(-1) - changed.softmax(-1)).abs().max().item(),
        "argmax_changed": int((full.argmax(-1) != changed.argmax(-1)).sum()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=MODEL_ID)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--gen-length", type=int, default=512)
    ap.add_argument("--gsm8k", default="data/gsm8k_test.jsonl")
    ap.add_argument("--key", default="smoke-key-0")
    ap.add_argument("--out", default="runs/smoke.json")
    ap.add_argument("--leak-only", action="store_true", help="only run the block-causal checks")
    args = ap.parse_args()

    t0 = time.time()
    llada = LLaDA21(args.model_dir, device=args.device, dtype=args.dtype)
    print(f"loaded on {llada.device} ({llada.dtype}) in {time.time() - t0:.0f}s")
    print(f"mask_id {llada.mask_id} (expect {EXPECTED_MASK_ID}), eos_id {llada.eos_id} (expect {EXPECTED_EOS_ID})")
    assert llada.mask_id == EXPECTED_MASK_ID and llada.eos_id == EXPECTED_EOS_ID

    key = args.key.encode()
    vocab = llada.model.config.vocab_size
    rows = load_test(args.gsm8k)[: args.n]
    first = llada.encode_chat(rows[0]["question"] + PROMPT_SUFFIX)
    leak = {name: block_causal_check(llada, first, hf_mask) for name, hf_mask in [("ours", False), ("hf", True)]}
    for name, r in leak.items():
        print(f"block-causal check, {name} mask: max prompt-logit change from a later block {r['leak']:.4g} "
              f"(bf16 noise floor {r['floor']:.4g}), max prob change {r['leak_prob']:.3g}, "
              f"argmax changed at {r['argmax_changed']}/{QUALITY['block_length']} positions")
    if args.leak_only:
        return

    results = []
    for i, row in enumerate(rows):
        question = row["question"] + PROMPT_SUFFIX
        prompt = llada.encode_chat(question)
        rec = {"index": i, "gold": row["answer"], "prompt_tokens": prompt.shape[1]}

        sync(llada.device)
        t = time.time()
        ref = llada.model.generate(
            inputs=prompt, temperature=0.0, gen_length=args.gen_length, block_length=QUALITY["block_length"],
            threshold=QUALITY["threshold"], editing_threshold=QUALITY["editing_threshold"],
            max_post_steps=QUALITY["max_post_steps"], eos_early_stop=True,
            eos_id=llada.eos_id, mask_id=llada.mask_id,
        )[0].tolist()
        sync(llada.device)
        ref = ref[: ref.index(llada.eos_id)] if llada.eos_id in ref else ref
        rec["reference"] = {"seconds": time.time() - t, "correct": is_correct(llada.decode(ref), row["answer"])}

        runs = {
            "hf_mask": dict(editing=True, hf_mask=True),
            "clean_off": dict(editing=False),
            "clean_on": dict(editing=True),
            "native_off": dict(editing=False, temperature=1.0, seed=i),
            "native_on": dict(editing=True, temperature=1.0, seed=i),
            "ctrl_off": dict(editing=False, temperature=1.0, key=b"control-" + key),
            "ctrl_on": dict(editing=True, temperature=1.0, key=b"control-" + key),
            "wm_off": dict(editing=False, temperature=1.0, key=key),
            "wm_on": dict(editing=True, temperature=1.0, key=key),
        }
        gens = {}
        for name, kw in runs.items():
            sync(llada.device)
            t = time.time()
            gen = gens[name] = llada.generate(question, gen_length=args.gen_length, **kw)
            sync(llada.device)
            seconds = time.time() - t
            text = llada.decode(gen.tokens)
            det = score_tokens(gen.tokens, key, vocab)
            rec[name] = {
                "correct": is_correct(text, row["answer"]),
                "tokens": len(gen.tokens),
                "hit_eos": gen.hit_eos,
                "n_forward": gen.n_forward,
                "n_edits": len(gen.edits),
                "n_visible_edits": len(gen.visible_edits),
                "repeats": repeated_words(text),
                "p_value": det.p_value,
                "seconds": seconds,
                "sec_per_forward": seconds / max(gen.n_forward, 1),
                "text": text,
                "token_ids": gen.tokens,
                # position, old, new, forward, old_probability, new_probability, entropy, post_refinement
                "edits": [list(astuple(e)) for e in gen.edits],
            }
        rec["hf_mask_matches_reference"] = gens["hf_mask"].tokens == ref
        results.append(rec)
        print(
            f"[{i}] gold {row['answer']:>6} | ref {'ok ' if rec['reference']['correct'] else 'BAD'} match {rec['hf_mask_matches_reference']} | "
            + " | ".join(
                f"{n}: {'ok ' if rec[n]['correct'] else 'BAD'} edits {rec[n]['n_visible_edits']}/{rec[n]['n_edits']} "
                f"rep {rec[n]['repeats']} p {rec[n]['p_value']:.1e}"
                for n in runs
            )
            + f" | {rec['clean_on']['sec_per_forward']:.2f} s/fwd",
            flush=True,
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"device": str(llada.device), "block_causal_leak": leak, "results": results}, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
