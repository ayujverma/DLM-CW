"""Stage A of the watermark-design plan: is the detector the bottleneck? Score the same keyed Gumbel answers
(evaluate.py rows) with four detectors (dlmcw.detectors), each with an exact per-text p-value:

  plain        the usual Gumbel score, sum -log(1 - u)
  entropy k1/k2  the same, each token weighted by the entropy of the model's distribution there
  match k1/k2  final-context match: x_i == argmax_v [log q_i(v) + G_i(v)] with q_i recomputed from the final
               text (k1: as it is, LLaDA's editor view; k2: every second position masked, one class at a time)
  oracle       the generator's own probabilities of the keyed tokens (Generation.token_probs): an upper bound
               for any detector that knew them. If it is not much better than plain, model-aware detection on
               this output is dead.

Unwatermarked rows (clean_*, native_*) are scored with the detection key and NULL_KEYS other keys: their
rate of p <= alpha is the false-positive rate (the oracle has no null rows: its null is exact by construction).

  python scripts/stage_a.py --task humaneval --answers runs/humaneval/shard0.jsonl --out runs/stage_a/humaneval.jsonl
  python scripts/stage_a.py --summarize runs/stage_a/humaneval.jsonl
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

from dlmcw import capacity
from dlmcw.detectors import entropy_weighted_p, match_p, oracle_p
from dlmcw.fixed_point import FixedPoint
from dlmcw.llada import MODEL_ID, QUALITY, LLaDA21
from dlmcw.watermark import gamma_p_value, scores_and_noise
from evaluate import DEFAULT_DATA, load_problems

CONDITIONS = "wm_off,wm_on,native_off,native_on,clean_off,clean_on"
DETECTORS = ["plain", "entropy k1", "entropy k2", "match k1", "match k2", "oracle"]
NULL_KEYS = 5


def scores(llada: LLaDA21, x, n_prompt: int, tokens: list[int], keys: list[bytes], rng: np.random.Generator) -> list[dict]:
    """Per key: {detector: p-value} (no oracle), plus the match rate and its mean under the null."""
    vocab, block = llada.model.config.vocab_size, QUALITY["block_length"]
    keyed = [scores_and_noise(tokens, k, vocab) for k in keys]  # the key's token scores and Gumbel noise
    out = [{"plain": gamma_p_value(len(e), sum(e))} for e, _ in keyed]
    for pass_ in ("k1", "k2"):
        fp = FixedPoint(llada.forward_rows, len(x), n_prompt, len(tokens), vocab_size=vocab, mask_id=llada.mask_id,
                        eos_id=llada.eos_id, block_length=block, pass_=pass_, tau=1.0, min_prob=0.0, device=x.device)
        marks = fp.detect(x, keys, [g for _, g in keyed])
        q = marks.q[marks.free]
        for (e, _), m, rec in zip(keyed, marks.matched[:, marks.free], out):
            rec[f"entropy {pass_}"] = entropy_weighted_p(marks.entropy, e, rng)
            rec[f"match {pass_}"] = match_p(q, m, rng)
            rec[f"matched {pass_}"] = [round(float(m.mean()), 4), round(float(q.mean()), 4)]  # observed, null mean
    return out


def run(args: argparse.Namespace) -> None:
    problems = load_problems(args.task, args.data)
    conditions = set(args.conditions.split(","))
    rows = [r for p in args.answers for r in map(json.loads, Path(p).read_text().splitlines()) if r["condition"] in conditions]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        text = out.read_text()
        if not text.endswith("\n"):  # killed mid-write: drop the partial row
            out.write_text(text := text[: text.rfind("\n") + 1])
        done = {(r["index"], r["condition"], r["scope"]) for r in map(json.loads, text.splitlines())}
    rows = [r for r in rows if (r["index"], r["condition"], r["scope"]) not in done]
    if not rows:
        print("nothing to do")
        return
    llada = LLaDA21(args.model_dir, device=args.device, dtype=args.dtype)
    key, block = args.key.encode(), QUALITY["block_length"]
    with out.open("a") as f:
        for r in rows:
            problem = problems[r["index"]]
            if problem["id"] != r["id"]:
                raise SystemExit(f"row {r['index']} is {r['id']} but the data has {problem['id']}: wrong --task/--data")
            t = time.time()
            marked = r["condition"].startswith("wm_")
            keys = [key] + ([] if marked else [f"stage-a-null-{j}".encode() for j in range(NULL_KEYS)])
            rec = {"index": r["index"], "id": r["id"], "condition": r["condition"], "scope": r["scope"],
                   "correct": r["correct"], "n_tokens": len(r["tokens"]), "watermarked": marked}
            if r["tokens"]:
                prompt = llada.encode_chat(problem["prompt"])
                x = capacity.full_sequence(prompt, r["tokens"], r["hit_eos"], llada.eos_id, block)
                rng = np.random.default_rng(zlib.crc32(f"{r['index']}/{r['condition']}/{r['scope']}".encode()))
                rec["keys"] = scores(llada, x, prompt.shape[1], r["tokens"], keys, rng)
            else:  # an empty answer carries nothing
                rec["keys"] = [{d: 1.0 for d in DETECTORS[:-1]} for _ in keys]
            if marked:
                p = np.array(r["token_probs"])[np.array(r["token_keyed"], dtype=bool)]
                rec["keys"][0]["oracle"] = oracle_p(r["token_probs"], r["token_keyed"])
                rec["oracle_bits"] = round(float(-np.log2(p).sum()), 4)
                rec["n_keyed"] = int(len(p))
            rec["seconds"] = round(time.time() - t, 3)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(f"{r['id']} {r['condition']} {r['scope']} " + " ".join(
                f"{d}={rec['keys'][0][d]:.3g}" for d in DETECTORS if d in rec["keys"][0]) + f" {rec['seconds']:.1f}s", flush=True)


def summarize(paths: list[str]) -> None:
    groups = defaultdict(list)
    for p in paths:
        for r in map(json.loads, Path(p).read_text().splitlines()):
            groups[(r["condition"], r["scope"])].append(r)
    pct = lambda x: f"{100 * x:.1f}"  # noqa: E731
    print("Watermarked rows: TPR at 1% / 5% FPR with the detection key. Unwatermarked rows: false-positive rate at "
          f"1% / 5% over the detection key and {NULL_KEYS} others. The oracle is a bound, not a detector anyone can run: "
          "its p-value is 2^-bits of the keyed tokens (exact null, no rows).\n")
    print("| condition | scope | n | pass@1 | " + " | ".join(DETECTORS) + " | oracle bits mean / median | "
          "matched k1: observed / null | matched k2: observed / null |")
    print("| --- | --- |" + " ---: |" * (len(DETECTORS) + 5))
    joint = []
    for (cond, scope), rs in sorted(groups.items()):
        graded = rs[0]["correct"] is not None
        cells = []
        for d in DETECTORS:
            ps = [k[d] for r in rs for k in r["keys"][: 1 if r["watermarked"] else None] if d in k]
            cells.append(f"{pct(np.mean(np.array(ps) <= 0.01))} / {pct(np.mean(np.array(ps) <= 0.05))}" if ps else "-")
        bits = [r["oracle_bits"] for r in rs if "oracle_bits" in r]
        matched = []
        for p in ("k1", "k2"):
            m = np.array([r["keys"][0][f"matched {p}"] for r in rs if f"matched {p}" in r["keys"][0]]).reshape(-1, 2)
            matched.append(f"{m[:, 0].mean():.3f} / {m[:, 1].mean():.3f}" if len(m) else "-")
        acc = pct(statistics.mean(r["correct"] for r in rs)) if graded else "-"
        print(f"| {cond} | {scope} | {len(rs)} | {acc} | " + " | ".join(cells) + " | "
              + (f"{statistics.mean(bits):.2f} / {statistics.median(bits):.2f}" if bits else "-") + f" | {matched[0]} | {matched[1]} |")
        if graded and rs[0]["watermarked"]:
            joint.append((cond, scope, [statistics.mean(r["correct"] and r["keys"][0].get(d, 1.0) <= 0.01 for r in rs)
                                        for d in DETECTORS]))
    if joint:
        print("\nCorrect and detected at 1% FPR (share of all answers):\n")
        print("| condition | scope | " + " | ".join(DETECTORS) + " |")
        print("| --- | --- |" + " ---: |" * len(DETECTORS))
        for cond, scope, js in joint:
            print(f"| {cond} | {scope} | " + " | ".join(pct(j) for j in js) + " |")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summarize", nargs="+", metavar="JSONL", help="print the Stage A tables of these outputs and exit")
    ap.add_argument("--model-dir", default=MODEL_ID)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--task", choices=["humaneval", "mbpp", "waterbench"], default="humaneval")
    ap.add_argument("--data", help="task data (default: data/<official name>)")
    ap.add_argument("--answers", nargs="+", help="evaluate.py output")
    ap.add_argument("--conditions", default=CONDITIONS, help="rows of --answers to score")
    ap.add_argument("--key", default="wm-key-0", help="the detection key evaluate.py used (its --key)")
    ap.add_argument("--out", help="JSONL to append to (default: runs/stage_a/<task>.jsonl)")
    args = ap.parse_args()
    if args.summarize:
        summarize(args.summarize)
        return
    if not args.answers:
        ap.error("--answers is required (or --summarize)")
    args.data = args.data or DEFAULT_DATA[args.task]
    args.out = args.out or f"runs/stage_a/{args.task}.jsonl"
    run(args)


if __name__ == "__main__":
    main()
