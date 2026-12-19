"""Is batched generation the same computation as one answer at a time, up to bf16 rounding? And how fast?

1. Logits: the first block of one HumanEval+ prompt, computed alone, alone again, in a batch of identical
   copies, and right-padded in a batch with longer prompts. Each is compared with "alone" and with the
   bf16 noise floor (the same block computed with a later block present: a shape change only, see
   scripts/smoke.py). Differences at the floor's size mean the batch changes only rounding; much larger
   ones mean a bug.
2. Speed: greedy answers (editing on) to --n HumanEval+ problems, one at a time on the original path and with
   `generate_many` at each --batch-sizes: wall time, peak GPU memory, pass rate (base and plus tests), and how many answers are
   token-identical to the original path. In bf16 a rounding difference can tip a near-tie, after which an
   answer drifts, so identical counts can be low while accuracy matches.

  python scripts/batch_check.py --device cuda --n 24 --batch-sizes 1,4,8,16 --out runs/batch_check.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from smoke import block_causal_check, sync

from dlmcw import code
from dlmcw.llada import MODEL_ID, QUALITY, LLaDA21
from dlmcw.sampler import Decoder, generate_batch


class _FirstForward(Exception):
    pass


def first_block_logits(llada: LLaDA21, prompts: list[torch.Tensor]) -> torch.Tensor:
    """Logits (B, block_length, vocab) of the first forward pass of `prompts` run as one batch."""
    settings = {**QUALITY, "mask_id": llada.mask_id, "eos_id": llada.eos_id}
    seen = []

    def model(*args):
        seen.append(llada.forward_rows(*args).float())
        raise _FirstForward

    try:
        list(generate_batch(model, [Decoder(p, **settings) for p in prompts], len(prompts)))
    except _FirstForward:
        pass
    return seen[0]


def compare(a: torch.Tensor, b: torch.Tensor) -> dict:
    return {"max_abs": (a - b).abs().max().item(), "top1_agree": (a.argmax(-1) == b.argmax(-1)).float().mean().item()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=MODEL_ID)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--humaneval", default="data/HumanEvalPlus.jsonl.gz")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--batch-sizes", default="1,4,8,16")
    ap.add_argument("--gen-length", type=int, default=1024)
    ap.add_argument("--out", default="runs/batch_check.json")
    args = ap.parse_args()

    llada = LLaDA21(args.model_dir, device=args.device)
    tasks = code.load_tasks("humaneval", args.humaneval)[: args.n]
    questions = [t["prompt"] for t in tasks]
    prompts = [llada.encode_chat(q) for q in questions]

    # 1. logits
    order = sorted(range(len(prompts)), key=lambda i: prompts[i].shape[1])
    short, longest = prompts[order[0]], [prompts[i] for i in order[-5:]]
    alone = first_block_logits(llada, [short])[0]
    logits = {
        "alone_again": compare(first_block_logits(llada, [short])[0], alone),
        "six_copies": max((compare(r, alone) for r in first_block_logits(llada, [short] * 6)),
                          key=lambda c: c["max_abs"]),
        "padded_in_mixed_batch": compare(first_block_logits(llada, [short, *longest])[0], alone),
        "noise_floor": block_causal_check(llada, short, hf_mask=False)["floor"],
        "padding_tokens": max(p.shape[1] for p in longest) - short.shape[1],
    }
    print("logits vs alone:", json.dumps(logits, indent=1), flush=True)

    # 2. speed
    def run(name, batch_size):
        if llada.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        sync(llada.device)
        t = time.time()
        if batch_size is None:
            gens = [llada.generate(q, editing=True, gen_length=args.gen_length) for q in questions]
        else:
            requests = [(q, dict(editing=True, gen_length=args.gen_length)) for q in questions]
            got = {j: g for j, g, _ in llada.generate_many(requests, batch_size=batch_size)}
            gens = [got[j] for j in range(len(questions))]
        sync(llada.device)
        seconds = time.time() - t
        peak = torch.cuda.max_memory_allocated() / 1e9 if llada.device.type == "cuda" else float("nan")
        correct = sum(code.grade(llada.decode(g.tokens), t)[1] for g, t in zip(gens, tasks))  # plus tests
        print(f"{name}: {seconds:.0f}s, {seconds / len(questions):.1f} s/answer, peak {peak:.1f} GB, "
              f"{correct}/{len(questions)} correct", flush=True)
        return {"name": name, "batch_size": batch_size, "seconds": seconds, "peak_gb": peak, "correct": correct,
                "tokens": [g.tokens for g in gens]}

    speed = [run("original path", None)]
    for b in map(int, args.batch_sizes.split(",")):
        speed.append(run(f"generate_many, batch {b}", b))
    base = speed[0]
    print("| run | s/answer | speed-up | peak GB | correct | identical to original |")
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    for s in speed:
        s["identical"] = sum(a == b for a, b in zip(s["tokens"], base["tokens"]))
        print(f"| {s['name']} | {s['seconds'] / args.n:.1f} | {base['seconds'] / s['seconds']:.2f}x | "
              f"{s['peak_gb']:.1f} | {s['correct']}/{args.n} | {s['identical']}/{args.n} |")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"device": str(llada.device), "logits": logits, "speed": speed}, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
