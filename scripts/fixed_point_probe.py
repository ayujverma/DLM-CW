"""Watermark finished native answers with the masked-set and fixed-point methods (dlmcw.fixed_point), grade
them, and detect them. This measures what the capacity audit can only predict: how many tokens change,
whether the code still passes, whether polishing converges, and how strong the mark is.

  python scripts/fixed_point_probe.py --task humaneval --answers runs/humaneval/shard0.jsonl --out runs/fixed_point/humaneval.jsonl
  python scripts/fixed_point_probe.py --summarize runs/fixed_point/humaneval.jsonl

Each (answer, setting) row holds the native answer under NULL_KEYS random keys (its p-values give the
false-positive rate, and its match counts check Theorem 1: they should average sum q~(x_i)) and one entry per
watermark key. Keys differ per answer, as keying the noise by the prompt would make them, so answers can be
pooled (Fisher's method). Each watermarked answer is detected twice: on the same sequence shape as the
watermark pass, and with one more block of EOS appended, which leaves the text alone but changes the bf16
arithmetic, as a detector on other hardware or in another batch would. Reruns skip rows already in --out.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
import zlib
from pathlib import Path

import numpy as np
import torch

from dlmcw import capacity
from dlmcw.detectors import fisher, match_p
from dlmcw.fixed_point import FixedPoint, Marks
from dlmcw.llada import MODEL_ID, QUALITY, LLaDA21
from dlmcw.watermark import gumbel_noise
from evaluate import DEFAULT_DATA, load_problems

SETTINGS = [("masked", 0.7), ("masked", 1.0), ("masked", 1.3), ("k2", 1.0), ("k2", 1.3), ("k1", 1.0)]
MIN_PROB = 1e-3
NULL_KEYS = 4


def evidence(marks: Marks, k: int, rng: np.random.Generator) -> dict:
    q, m = marks.q[marks.free], marks.matched[k][marks.free]
    return {"p": match_p(q, m, rng), "matched": int(m.sum()), "free": int(len(q)),
            "bits": round(float(-np.log2(q[m]).sum()), 4)}


def run(args: argparse.Namespace) -> None:
    problems = load_problems(args.task, args.data)
    rows = [r for p in args.answers for r in map(json.loads, Path(p).read_text().splitlines())]
    rows = sorted((r for r in rows if r["condition"] == args.condition), key=lambda r: r["index"])[: args.limit or None]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        text = out.read_text()
        if not text.endswith("\n"):  # killed mid-write: drop the partial row
            out.write_text(text := text[: text.rfind("\n") + 1])
        done = {(r["index"], r["pass"], r["tau"]) for r in map(json.loads, text.splitlines())}
    todo = [(r, [s for s in SETTINGS if (r["index"], *s) not in done]) for r in rows if r["tokens"]]
    todo = [(r, settings) for r, settings in todo if settings]
    if not todo:
        print("nothing to do")
        return
    llada = LLaDA21(args.model_dir, device=args.device, dtype=args.dtype)
    vocab, block = llada.model.config.vocab_size, QUALITY["block_length"]
    with out.open("a") as f:
        for r, settings in todo:
            problem = problems[r["index"]]
            if problem["id"] != r["id"]:
                raise SystemExit(f"row {r['index']} is {r['id']} but the data has {problem['id']}: wrong --task/--data")
            prompt = llada.encode_chat(problem["prompt"])
            x0 = capacity.full_sequence(prompt, r["tokens"], r["hit_eos"], llada.eos_id, block)
            n_prompt, n = prompt.shape[1], len(r["tokens"])
            eos_block = torch.full((block,), llada.eos_id, dtype=x0.dtype, device=x0.device)
            null_keys = [f"null-{r['index']}-{j}".encode() for j in range(NULL_KEYS)]
            keys = [f"fp-{r['index']}-{k}".encode() for k in range(args.keys)]
            noise = {k: gumbel_noise(k, list(range(n)), vocab) for k in null_keys + keys}  # on the CPU, shared
            for pass_, tau in settings:
                t0 = time.time()
                kw = dict(vocab_size=vocab, mask_id=llada.mask_id, eos_id=llada.eos_id, block_length=block,
                          pass_=pass_, tau=tau, min_prob=MIN_PROB, device=x0.device)
                fp = FixedPoint(llada.forward_rows, len(x0), n_prompt, n, **kw)
                other_shape = FixedPoint(llada.forward_rows, len(x0) + block, n_prompt, n, **kw)
                rng = np.random.default_rng(zlib.crc32(f"{r['index']}/{pass_}/{tau}".encode()))
                null = fp.detect(x0, null_keys, [noise[k] for k in null_keys])
                nulls = [evidence(null, j, rng) for j in range(NULL_KEYS)]
                marked = []
                for k, key in enumerate(keys):
                    x, sweeps, converged = fp.watermark(x0, key, noise=noise[key])
                    tokens = x[n_prompt : n_prompt + n].tolist()
                    same = evidence(fp.detect(x, [key], [noise[key]]), 0, rng)
                    shape = evidence(other_shape.detect(torch.cat([x, eos_block]), [key], [noise[key]]), 0, rng)
                    marked.append({"key": k, "sweeps": sweeps, "converged": converged,
                                   "changed": sum(a != b for a, b in zip(tokens, r["tokens"])),
                                   "correct": problem["grade"](llada.decode(tokens))["correct"], **same,
                                   "p_other_shape": shape["p"], "matched_other_shape": shape["matched"]})
                rec = {"index": r["index"], "id": r["id"], "pass": pass_, "tau": tau, "native_correct": r["correct"],
                       "n_tokens": n, "null_p": [e["p"] for e in nulls], "null_matched": [e["matched"] for e in nulls],
                       "null_expected": round(float(null.q[null.free].sum()), 4), "marked": marked,
                       "seconds": round(time.time() - t0, 3)}
                f.write(json.dumps(rec) + "\n")
                f.flush()
                print(f"{r['id']} {pass_} tau={tau} " + "; ".join(
                    f"sweeps {m['sweeps']}{'' if m['converged'] else '!'} changed {m['changed']} correct {m['correct']} "
                    f"{m['bits']:.1f} bits p={m['p']:.2g} (other shape {m['p_other_shape']:.2g})" for m in marked)
                    + f" {rec['seconds']:.0f}s", flush=True)


def summarize(paths: list[str], seed: int) -> None:
    recs = [r for p in paths for r in map(json.loads, Path(p).read_text().splitlines())]
    rng = np.random.default_rng(seed)
    pct = lambda x: f"{100 * x:.1f}"  # noqa: E731
    graded = bool(recs) and recs[0]["native_correct"] is not None  # code; prose has no right answer
    print("Quality: pass@1 of the native answers and of every watermarked version (one per key), and how the\n"
          "watermark moved answers between passing and failing.\n")
    print("| pass | tau | answers | native pass@1 | watermarked pass@1 | right to wrong | wrong to right | "
          "changed tokens | converged | sweeps |")
    print("| --- | ---: |" + " ---: |" * 8)
    table = []
    for pass_, tau in SETTINGS:
        rs = [r for r in recs if r["pass"] == pass_ and r["tau"] == tau]
        if not rs:
            continue
        pairs = [(r["native_correct"], m) for r in rs for m in r["marked"]]
        ms = [m for _, m in pairs]
        if graded:
            quality = (f"{pct(statistics.mean(r['native_correct'] for r in rs))} | {pct(statistics.mean(m['correct'] for m in ms))} | "
                       f"{pct(statistics.mean(c and not m['correct'] for c, m in pairs))} | "
                       f"{pct(statistics.mean(not c and m['correct'] for c, m in pairs))}")
        else:
            quality = "- | - | - | -"
        print(f"| {pass_} | {tau} | {len(rs)} | {quality} | {statistics.mean(m['changed'] for m in ms):.2f} | "
              f"{pct(statistics.mean(m['converged'] for m in ms))} | {statistics.mean(m['sweeps'] for m in ms):.2f} |")
        table.append((pass_, tau, rs, ms))
    print("\nDetection: TPR at 1% / 5% FPR per answer, exact null (dlmcw.detectors.match_p); pooled answers by Fisher's\n"
          "method; the null rows are the native answers under random keys.\n")
    print("| pass | tau | bits mean / median | TPR@1 / @5 | TPR@1, other shape | matches kept, other shape | "
          "pooled 3 / 5 / 8: TPR@1 | null FPR@1 / @5 | null matches: observed / expected | correct and detected@1 |")
    print("| --- | ---: |" + " ---: |" * 8)
    for pass_, tau, rs, ms in table:
        p = np.array([m["p"] for m in ms])
        bits = [m["bits"] for m in ms]
        kept = sum(m["matched_other_shape"] for m in ms) / max(1, sum(m["matched"] for m in ms))
        pooled = []
        for size in (3, 5, 8):
            if len(rs) < size:
                pooled.append("-")
                continue
            hits = [fisher([rs[i]["marked"][rng.integers(len(rs[i]["marked"]))]["p"]
                            for i in rng.choice(len(rs), size, replace=False)]) <= 0.01 for _ in range(2000)]
            pooled.append(pct(np.mean(hits)))
        null = np.array([q for r in rs for q in r["null_p"]])
        observed = statistics.mean(m for r in rs for m in r["null_matched"])
        expected = statistics.mean(r["null_expected"] for r in rs)
        joint = pct(statistics.mean(bool(m["correct"]) and m["p"] <= 0.01 for m in ms)) if graded else "-"
        print(f"| {pass_} | {tau} | {statistics.mean(bits):.2f} / {statistics.median(bits):.2f} | "
              f"{pct(np.mean(p <= 0.01))} / {pct(np.mean(p <= 0.05))} | "
              f"{pct(np.mean(np.array([m['p_other_shape'] for m in ms]) <= 0.01))} | {pct(kept)} | {' / '.join(pooled)} | "
              f"{pct(np.mean(null <= 0.01))} / {pct(np.mean(null <= 0.05))} | {observed:.2f} / {expected:.2f} | {joint} |")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summarize", nargs="+", metavar="JSONL", help="print the probe summary of these outputs and exit")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model-dir", default=MODEL_ID)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--task", choices=["humaneval", "mbpp", "waterbench"], default="humaneval")
    ap.add_argument("--data", help="task data (default: data/<official name>)")
    ap.add_argument("--answers", nargs="+", help="evaluate.py output with the native answers")
    ap.add_argument("--condition", default="clean_on", help="which rows of --answers are the native answers")
    ap.add_argument("--keys", type=int, default=3, help="watermark keys per answer and setting")
    ap.add_argument("--limit", type=int, default=0, help="first N native answers (0 = all)")
    ap.add_argument("--out", help="JSONL to append to (default: runs/fixed_point/<task>.jsonl)")
    args = ap.parse_args()
    if args.summarize:
        summarize(args.summarize, args.seed)
        return
    if not args.answers:
        ap.error("--answers is required (or --summarize)")
    args.data = args.data or DEFAULT_DATA[args.task]
    args.out = args.out or f"runs/fixed_point/{args.task}.jsonl"
    run(args)


if __name__ == "__main__":
    main()
