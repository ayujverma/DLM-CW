"""Run LLaDA2.1-mini on GSM8K test questions and write one JSON line per (question, condition).

Conditions (each with editing off and on; "on" is the model card's quality mode):
  clean_off / clean_on    greedy
  native_off / native_on  T=1, fresh multinomial noise every step (seeded), as the model's own sampler
  ctrl_off / ctrl_on      T=1, keyed Gumbel noise fixed per position, with a control key never detected
  wm_off / wm_on          T=1, keyed Gumbel noise with the detection key
  clean_on_hfmask  as clean_on, but with the 0/1 mask the model's own generate passes (earlier blocks
                   can see the current one); for comparison with numbers produced by that generate

Shard with --shard/--num-shards to run one process per GPU. Reruns skip rows already in --out.

  python scripts/eval_gsm8k.py --conditions clean_on,clean_off --out runs/gsm8k/shard0.jsonl
  python scripts/eval_gsm8k.py --summarize runs/gsm8k/*.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from dataclasses import astuple
from pathlib import Path

from dlmcw.gsm8k import PROMPT_SUFFIX, is_correct, load_test
from dlmcw.llada import MODEL_ID, LLaDA21
from dlmcw.watermark import score_tokens

CONDITIONS = {
    "clean_off": dict(editing=False),
    "clean_on": dict(editing=True),
    "native_off": dict(editing=False, temperature=1.0, seed=0),
    "native_on": dict(editing=True, temperature=1.0, seed=0),
    "ctrl_off": dict(editing=False, temperature=1.0, key="control"),
    "ctrl_on": dict(editing=True, temperature=1.0, key="control"),
    "wm_off": dict(editing=False, temperature=1.0, key="detect"),
    "wm_on": dict(editing=True, temperature=1.0, key="detect"),
    "clean_on_hfmask": dict(editing=True, hf_mask=True),
}


def run(args: argparse.Namespace) -> None:
    conditions = args.conditions.split(",")
    unknown = set(conditions) - set(CONDITIONS)
    if unknown:
        raise SystemExit(f"unknown conditions {sorted(unknown)}; choose from {list(CONDITIONS)}")
    key = args.key.encode()
    keys = {"detect": key, "control": args.control_key.encode()}
    if keys["detect"] == keys["control"]:
        raise SystemExit("--key and --control-key must differ")

    rows = load_test(args.gsm8k)
    indices = [i for i in range(len(rows)) if i % args.num_shards == args.shard]
    if args.limit:
        indices = indices[: args.limit]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {(r["index"], r["condition"]) for r in map(json.loads, out.read_text().splitlines())}

    llada = LLaDA21(args.model_dir, device=args.device, dtype=args.dtype)
    vocab = llada.model.config.vocab_size
    with out.open("a") as f:
        for i in indices:
            question = rows[i]["question"] + PROMPT_SUFFIX
            for cond in conditions:
                if (i, cond) in done:
                    continue
                kw = dict(CONDITIONS[cond])
                if "key" in kw:
                    kw["key"] = keys[kw["key"]]
                if "seed" in kw:
                    kw["seed"] = args.seed * 100003 + i  # a different native draw for every question
                t = time.time()
                gen = llada.generate(question, gen_length=args.gen_length, **kw)
                text = llada.decode(gen.tokens)
                rec = {
                    "index": i,
                    "condition": cond,
                    "gold": rows[i]["answer"],
                    "correct": is_correct(text, rows[i]["answer"]),
                    "n_tokens": len(gen.tokens),
                    "hit_eos": gen.hit_eos,
                    "n_forward": gen.n_forward,
                    "n_visible_edits": len(gen.visible_edits),
                    "repeats": gen.repeats,
                    # position, old, new, forward, old_probability, new_probability, entropy, post_refinement
                    "edits": [list(astuple(e)) for e in gen.edits],
                    "p_value": score_tokens(gen.tokens, key, vocab).p_value,
                    "seconds": round(time.time() - t, 3),
                    "tokens": gen.tokens,
                    "text": text,
                }
                f.write(json.dumps(rec) + "\n")
                f.flush()
                print(f"{i} {cond} correct={rec['correct']} edits={len(gen.edits)} "
                      f"fwd={gen.n_forward} {rec['seconds']:.1f}s", flush=True)


def summarize(paths: list[str]) -> None:
    by_cond = defaultdict(list)
    for p in paths:
        for r in map(json.loads, Path(p).read_text().splitlines()):
            by_cond[r["condition"]].append(r)
    print("| condition | n | accuracy | 95% CI | no EOS | visible edits | repeats | mean fwd | p<0.01 | s/question |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for cond, rs in by_cond.items():
        n = len(rs)
        acc = sum(r["correct"] for r in rs) / n
        half = 1.96 * math.sqrt(acc * (1 - acc) / n)
        print(
            f"| {cond} | {n} | {100 * acc:.2f} | ±{100 * half:.2f} | {sum(not r['hit_eos'] for r in rs)} | "
            f"{sum(r['n_visible_edits'] for r in rs) / n:.2f} | {sum(r['repeats'] for r in rs) / n:.2f} | {sum(r['n_forward'] for r in rs) / n:.1f} | "
            f"{sum(r['p_value'] < 0.01 for r in rs) / n:.3f} | {sum(r['seconds'] for r in rs) / n:.1f} |"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summarize", nargs="+", metavar="JSONL")
    ap.add_argument("--model-dir", default=MODEL_ID)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--gsm8k", default="data/gsm8k_test.jsonl")
    ap.add_argument("--conditions", default="clean_on,clean_off")
    ap.add_argument("--key", default="wm-key-0", help="detection key; p_value is always scored with it")
    ap.add_argument("--control-key", default="control-key-0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gen-length", type=int, default=2048)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="max questions in this shard (0 = all)")
    ap.add_argument("--out", default="runs/gsm8k/shard0.jsonl")
    args = ap.parse_args()
    if args.summarize:
        summarize(args.summarize)
    else:
        run(args)


if __name__ == "__main__":
    main()
