"""Watermark finished native answers with the masked-set and fixed-point methods (dlmcw.fixed_point), grade
them, and detect them. This measures what the capacity audit can only predict: how many tokens change,
whether the code still passes, whether polishing converges, and how strong the mark is.

  python scripts/fixed_point_probe.py --task humaneval --answers runs/humaneval/shard0.jsonl --out runs/fixed_point/humaneval.jsonl
  python scripts/fixed_point_probe.py --summarize runs/fixed_point/humaneval.jsonl

Each (answer, setting) row holds the native answer under NULL_KEYS random keys (its p-values give the
false-positive rate, and its match counts check Theorem 1: they should average sum q~(x_i)) and one entry per
watermark key. Keys differ per answer, as keying the noise by the prompt would make them, so answers can be
pooled (Fisher's method). "masked-context" is the masked set with one key for every answer and noise seeded by
each masked position's two neighbours (FixedPoint.context_noise), which a detector rebuilds from the key and the
answer alone; positions with the same neighbours count once, within an answer and across pooled answers, which
keeps the null exact. Each watermarked answer is detected twice: on the same sequence shape as the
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
from dlmcw.fixed_point import FixedPoint, Marks, first_of_each
from dlmcw.llada import MODEL_ID, QUALITY, LLaDA21
from dlmcw.watermark import gumbel_noise
from evaluate import DEFAULT_DATA, load_problems

SETTINGS = [("masked", 0.7), ("masked", 1.0), ("masked", 1.3), ("masked-context", 1.0), ("k2", 1.0), ("k2", 1.3),
            ("k1", 1.0)]
MIN_PROB = 1e-3
NULL_KEYS = 4


def evidence(marks: Marks, k: int, rng: np.random.Generator, first: np.ndarray | None = None) -> dict:
    """The match test at the positions that carry the mark (with context seeds: the first of each context)."""
    keep = marks.free if first is None else marks.free & first
    q, m = marks.q[keep], marks.matched[k][keep]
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
                context = pass_ == "masked-context"
                kw = dict(vocab_size=vocab, mask_id=llada.mask_id, eos_id=llada.eos_id, block_length=block,
                          pass_="masked" if context else pass_, tau=tau, min_prob=MIN_PROB, device=x0.device)
                fp = FixedPoint(llada.forward_rows, len(x0), n_prompt, n, **kw)
                other_shape = FixedPoint(llada.forward_rows, len(x0) + block, n_prompt, n, **kw)
                rng = np.random.default_rng(zlib.crc32(f"{r['index']}/{pass_}/{tau}".encode()))
                if context:  # one key for every answer; the detector rebuilds the noise from the text it reads
                    nk = [f"null-context-{j}".encode() for j in range(NULL_KEYS)]
                    wk = [f"fp-context-{k}".encode() for k in range(args.keys)]
                    seeded = {k: fp.context_noise(x0, k) for k in nk + wk}
                    nz, first = {k: s[0] for k, s in seeded.items()}, seeded[nk[0]][2]
                else:
                    nk, wk, nz, first = null_keys, keys, noise, None
                null = fp.detect(x0, nk, [nz[k] for k in nk])
                nulls = [evidence(null, j, rng, first) for j in range(NULL_KEYS)]
                marked = []
                for k, key in enumerate(wk):
                    x, sweeps, converged = fp.watermark(x0, key, noise=nz[key])
                    tokens = x[n_prompt : n_prompt + n].tolist()
                    wide = torch.cat([x, eos_block])
                    if context:
                        same_nz, ids, same_first = fp.context_noise(x, key)
                        wide_nz, _, wide_first = other_shape.context_noise(wide, key)
                    else:
                        same_nz, same_first, wide_nz, wide_first = nz[key], None, nz[key], None
                    marks = fp.detect(x, [key], [same_nz])
                    same = evidence(marks, 0, rng, same_first)
                    shape = evidence(other_shape.detect(wide, [key], [wide_nz]), 0, rng, wide_first)
                    marked.append({"key": k, "sweeps": sweeps, "converged": converged, "tokens": tokens,
                                   "changed": sum(a != b for a, b in zip(tokens, r["tokens"])),
                                   "correct": problem["grade"](llada.decode(tokens))["correct"], **same,
                                   "p_other_shape": shape["p"], "matched_other_shape": shape["matched"]})
                    if context:  # (context id, q~, matched) of the marks, to pool answers counting each id once
                        marked[-1]["pool"] = [[ids[j], float(f"{marks.q[j]:.7g}"), int(marks.matched[0, j])]
                                              for j in np.flatnonzero(marks.free & same_first)]
                keep = null.free if first is None else null.free & first
                rec = {"index": r["index"], "id": r["id"], "pass": pass_, "tau": tau, "native_correct": r["correct"],
                       "n_tokens": n, "null_p": [e["p"] for e in nulls], "null_matched": [e["matched"] for e in nulls],
                       "null_expected": round(float(null.q[keep].sum()), 4), "marked": marked,
                       "seconds": round(time.time() - t0, 3)}
                f.write(json.dumps(rec) + "\n")
                f.flush()
                print(f"{r['id']} {pass_} tau={tau} " + "; ".join(
                    f"sweeps {m['sweeps']}{'' if m['converged'] else '!'} changed {m['changed']} correct {m['correct']} "
                    f"{m['bits']:.1f} bits p={m['p']:.2g} (other shape {m['p_other_shape']:.2g})" for m in marked)
                    + f" {rec['seconds']:.0f}s", flush=True)


def pooled_p(rs: list[dict], group, context: bool, rng: np.random.Generator) -> float:
    """One p-value for a group of answers. Keys per answer: Fisher's method over one random key each. One key
    for every answer (context seeds): the match test over all their marks, each context id counted once."""
    if not context:
        return fisher([rs[i]["marked"][rng.integers(len(rs[i]["marked"]))]["p"] for i in group])
    k = rng.integers(len(rs[group[0]]["marked"]))
    pool = [e for i in group for e in rs[i]["marked"][k]["pool"]]
    keep = first_of_each([e[0] for e in pool])
    return match_p(np.array([e[1] for e in pool])[keep], np.array([e[2] for e in pool], dtype=bool)[keep], rng, n=2000)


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
          "method (masked-context: one match test over their marks, each context once); the null rows are the native\n"
          "answers under random keys.\n")
    print("| pass | tau | bits mean / median | TPR@1 / @5 | TPR@1, other shape | matches, other shape / same shape | "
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
            hits = [pooled_p(rs, rng.choice(len(rs), size, replace=False), pass_ == "masked-context", rng) <= 0.01
                    for _ in range(2000)]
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
