"""Capacity audit for a keyed fixed-point watermark (dlmcw.capacity): the go/no-go test before building it.

  python scripts/capacity_audit.py --task humaneval --answers runs/humaneval/shard0.jsonl --out runs/capacity/humaneval.jsonl
  python scripts/capacity_audit.py --summarize runs/capacity/humaneval.jsonl

Reads the --condition rows (default clean_on: greedy with editing, the model card's quality mode) of
scripts/evaluate.py output, runs both detector passes on each answer and writes its spots, one JSON line per
answer (reruns skip answers already in --out). --summarize prints, for tau 0.7 / 1.0 / 1.3 and gate none /
0.5, the bits each answer can carry, the expected number of changed tokens and the predicted detection
rates, then, for code, the doc's go/no-go rule.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np

from dlmcw import capacity
from dlmcw.llada import MODEL_ID, QUALITY, LLaDA21
from evaluate import DEFAULT_DATA, load_problems

TAUS = (0.7, 1.0, 1.3)
GATES = (None, 0.5)
ALPHAS = (0.05, 0.01)
POOLS = (3, 5, 8)  # answers pooled (Lambdas summed); the doc's rule uses 3
RULES = ("any text", "native null")


def read_rows(paths: list[str]) -> list[dict]:
    return [r for p in paths for r in map(json.loads, Path(p).read_text().splitlines())]


def run(args: argparse.Namespace) -> None:
    problems = load_problems(args.task, args.data)
    rows = sorted((r for r in read_rows(args.answers)
                   if r["condition"] == args.condition and r["index"] % args.num_shards == args.shard),
                  key=lambda r: r["index"])
    if not rows:
        raise SystemExit(f"no {args.condition} rows for shard {args.shard} in {args.answers}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        text = out.read_text()
        if not text.endswith("\n"):  # killed mid-write (e.g. at the job's time limit): drop the partial row
            text = text[: text.rfind("\n") + 1]
            out.write_text(text)
        done = {r["index"] for r in map(json.loads, text.splitlines())}

    llada = LLaDA21(args.model_dir, device=args.device, dtype=args.dtype)
    block = QUALITY["block_length"]
    with out.open("a") as f:
        for r in rows:
            if r["index"] in done:
                continue
            problem = problems[r["index"]]
            if problem["id"] != r["id"]:
                raise SystemExit(f"row {r['index']} is {r['id']} but the data has {problem['id']}: wrong --task/--data")
            t = time.time()
            prompt = llada.encode_chat(problem["prompt"])
            x = capacity.full_sequence(prompt, r["tokens"], r["hit_eos"], llada.eos_id, block)
            passes = capacity.answer_stats(llada.forward_rows, x, prompt.shape[1], len(r["tokens"]), llada.mask_id, block)
            rec = {"index": r["index"], "id": r["id"], "correct": r["correct"], "n_tokens": len(r["tokens"]),
                   "hit_eos": r["hit_eos"], "passes": passes, "seconds": round(time.time() - t, 3)}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            done.add(r["index"])
            print(f"{r['id']} tokens={rec['n_tokens']} spots k1={len(passes['k1']['spots'])} "
                  f"k2={len(passes['k2']['spots'])} {rec['seconds']:.1f}s", flush=True)


def pct(x: float) -> str:
    return "-" if x != x else f"{100 * x:.0f}%"


def summarize(paths: list[str], min_prob: float, eta: float, n_samples: int, seed: int) -> None:
    recs = list({r["index"]: r for r in read_rows(paths)}.values())
    code = bool(recs) and recs[0]["correct"] is not None
    subsets = [("all", recs)]
    if code and any(r["correct"] for r in recs):
        subsets.append(("correct", [r for r in recs if r["correct"]]))
    rng = np.random.default_rng(seed)
    print(f"{len(recs)} answers. Candidates: q >= {min_prob}; slip rate eta {eta}; {n_samples} draws per answer. "
          "Detection is predicted for a perfect fixed point; 'any text' controls false positives for every text, "
          "'native null' only for texts like the native answers (dlmcw.capacity). k1 is optimistic: a changed "
          "token stays visible at its own position, which can move the detector's q there.\n")
    print("Full-context entropy per answer, tau 1, whole vocabulary (bits, mean / median):")
    for name, rs in subsets:
        line = ", ".join(f"{p} {statistics.mean(e):.2f} / {statistics.median(e):.2f}"
                         for p in ("k1", "k2") for e in [[r["passes"][p]["entropy_bits"] for r in rs]])
        print(f"  {name} ({len(rs)}): {line}")
    pools = "/".join(map(str, POOLS))
    print("\n| answers | pass | tau | gate | bits mean / median | expected changes | "
          + " | ".join(f"{rule}, 1 answer: TPR@5 / @1 | {rule}, {pools} pooled: TPR@1" for rule in RULES) + " |")
    print("| --- | --- | ---: | --- | ---: | ---: |" + " ---: |" * 4)
    results = []
    for name, rs in subsets:
        for p in ("k1", "k2"):
            for tau in TAUS:
                for gate in GATES:
                    spots = [capacity.watermark_spots(r["passes"][p]["spots"], tau, gate, min_prob) for r in rs]
                    ev = [capacity.evidence(free, forced) for free, forced in spots]
                    sims = [capacity.simulate(free, eta, n_samples, rng) for free, _ in spots]
                    lam1, lam0 = [s[0] for s in sims], [s[1] for s in sims]
                    det = {(1, a): capacity.detection(lam1, lam0, a, 1, rng) for a in ALPHAS}
                    det |= {(n, 0.01): capacity.detection(lam1, lam0, 0.01, n, rng) for n in POOLS}
                    bits = [b for b, _ in ev]
                    changes = statistics.mean(c for _, c in ev)
                    cells = [f"{pct(det[1, 0.05][rule])} / {pct(det[1, 0.01][rule])} | "
                             + " / ".join(pct(det[n, 0.01][rule]) for n in POOLS) for rule in RULES]
                    print(f"| {name} | {p} | {tau} | {gate or 'none'} | {statistics.mean(bits):.2f} / "
                          f"{statistics.median(bits):.2f} | {changes:.2f} | " + " | ".join(cells) + " |")
                    results.append(dict(answers=name, pass_=p, tau=tau, gate=gate, changes=changes, det=det,
                                        entropy=statistics.mean(r["passes"][p]["entropy_bits"] for r in rs)))
    if code:
        print_rule([r for r in results if r["answers"] == "all"])


def print_rule(results: list[dict]) -> None:
    """The doc's go/no-go rule for code, on all answers, per pass and under each false-positive rule."""

    def label(r: dict, n: int, rule: str) -> str:
        return (f"tau {r['tau']}, gate {r['gate'] or 'none'}: {pct(r['det'][n, 0.01][rule])} at 1% FPR"
                f"{'' if n == 1 else f' with {n} answers pooled'}, {r['changes']:.2f} changes")

    print("\nGo/no-go rule for code (watermark-design doc; all answers; at most 2 expected changes per answer):")
    for p in ("k1", "k2"):
        affordable = [r for r in results if r["pass_"] == p and r["changes"] <= 2]
        for rule in RULES:
            per = [r for r in affordable if r["det"][1, 0.01][rule] >= 0.40]
            pooled = [r for r in affordable if r["det"][3, 0.01][rule] >= 0.90]
            if per:
                verdict = "build, per-answer detection passes (" + label(max(per, key=lambda r: r["det"][1, 0.01][rule]), 1, rule)
            elif pooled:
                verdict = "build with pooled detection (" + label(min(pooled, key=lambda r: r["changes"]), 3, rule)
            elif affordable:
                best = max(affordable, key=lambda r: r["det"][3, 0.01][rule])
                verdict = "neither branch passes (best pooled: " + label(best, 3, rule) + "; " + ", ".join(
                    f"{n} pooled {pct(best['det'][n, 0.01][rule])}" for n in POOLS[1:])
            else:
                verdict = "neither branch passes (no setting stays within 2 changes"
            print(f"  {p}, {rule}: {verdict})")
    entropy = [f"{r['pass_']} {r['entropy']:.2f}" for r in results if r["tau"] == 1.0 and r["gate"] is None]
    print("  full-context entropy, mean bits per answer (drop for code if under about 2): " + ", ".join(entropy))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summarize", nargs="+", metavar="JSONL", help="print the audit of these outputs and exit")
    ap.add_argument("--min-prob", type=float, default=1e-3, help="candidate floor of the watermark (summary)")
    ap.add_argument("--eta", type=float, default=1e-3, help="slip rate of the fixed point (summary)")
    ap.add_argument("--samples", type=int, default=2000, help="simulated keys per answer (summary)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model-dir", default=MODEL_ID)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--task", choices=["humaneval", "mbpp", "waterbench"], default="humaneval")
    ap.add_argument("--data", help="task data (default: data/<official name>)")
    ap.add_argument("--answers", nargs="+", help="evaluate.py output with the native answers")
    ap.add_argument("--condition", default="clean_on", help="which rows of --answers are the native answers")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--out", help="JSONL to append to (default: runs/capacity/<task>/shard<shard>.jsonl)")
    args = ap.parse_args()
    if args.summarize:
        if args.min_prob < capacity.STORE_MIN_PROB:
            ap.error(f"--min-prob must be at least {capacity.STORE_MIN_PROB}, the floor of the stored candidates")
        summarize(args.summarize, args.min_prob, args.eta, args.samples, args.seed)
        return
    if not args.answers:
        ap.error("--answers is required (or --summarize)")
    args.data = args.data or DEFAULT_DATA[args.task]
    args.out = args.out or f"runs/capacity/{args.task}/shard{args.shard}.jsonl"
    run(args)


if __name__ == "__main__":
    main()
