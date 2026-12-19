"""Watermark finished native answers with the masked-set and fixed-point methods (dlmcw.fixed_point), grade
them, and detect them. This measures what the capacity audit can only predict: how many tokens change,
whether the code still passes, whether polishing converges, and how strong the mark is.

  python scripts/fixed_point_probe.py --task humaneval --answers runs/humaneval/shard0.jsonl --out runs/fixed_point/humaneval.jsonl
  python scripts/fixed_point_probe.py --summarize runs/fixed_point/humaneval.jsonl
  python scripts/fixed_point_probe.py --repair --task humaneval --answers ... --out runs/fixed_point/humaneval_repair.jsonl

Each (answer, setting) row holds the native answer under NULL_KEYS random keys (its p-values give the
false-positive rate, and its match counts check Theorem 1: they should average sum q~(x_i)) and one entry per
watermark key. Keys differ per answer, as keying the noise by the prompt would make them, so answers can be
pooled (Fisher's method). "masked-context" is the masked set with one key for every answer and noise seeded by
each masked position's two neighbours (FixedPoint.context_noise), which a detector rebuilds from the key and the
answer alone; positions with the same neighbours count once, within an answer and across pooled answers, which
keeps the null exact. Each watermarked answer is detected twice: on the same sequence shape as the
watermark pass, and with one more block of EOS appended, which leaves the text alone but changes the bf16
arithmetic, as a detector on other hardware or in another batch would. Reruns skip rows already in --out.

--repair asks the project's question: when self-correction fixes a watermarked answer, does the fix come out
correct and still watermarked? Each watermarked answer then also goes through LLaDA's own editor, which cannot see
the watermark (dlmcw.sampler.self_correct, block by block as decoding runs it), and is graded and detected again.
The settings there leave unmarked positions at the native token (FixedPoint keep_unmarked), except "k1-gated":
the k1 pass with the gate at the editing threshold, so marks sit only where the editor is too unsure to overrule
them and every other position takes the top token, as the editor would. The native answer goes through the editor
too (the control: what editing alone does to pass@1). The null is unchanged: any text made without the key.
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
from dlmcw.sampler import self_correct
from dlmcw.watermark import gumbel_noise
from evaluate import DEFAULT_DATA, load_problems

SETTINGS = [("masked", 0.7), ("masked", 1.0), ("masked", 1.3), ("masked-context", 1.0), ("k2", 1.0), ("k2", 1.3),
            ("k1", 1.0)]
REPAIR_SETTINGS = [("masked", 1.0), ("masked", 1.3), ("masked-context", 1.0), ("k2", 1.0), ("k1-gated", 1.0)]
MIN_PROB = 1e-3
NULL_KEYS = 4


def evidence(marks: Marks, k: int, rng: np.random.Generator, first: np.ndarray | None = None) -> dict:
    """The match test at the positions that carry the mark (with context seeds: the first of each context)."""
    keep = marks.free if first is None else marks.free & first
    q, m = marks.q[keep], marks.matched[k][keep]
    return {"p": match_p(q, m, rng), "matched": int(m.sum()), "free": int(len(q)),
            "bits": round(float(-np.log2(q[m]).sum()), 4)}


def detect_text(fp: FixedPoint, x: torch.Tensor, key: bytes, noise: torch.Tensor, context: bool,
                rng: np.random.Generator) -> dict:
    """The match test on one text, as a detector with only the key and the text runs it: context seeds are
    rebuilt from the text. With context seeds also the marks (context id, q~, matched), to pool answers by."""
    ids = first = None
    if context:
        noise, ids, first = fp.context_noise(x, key)
    marks = fp.detect(x, [key], [noise])
    out = evidence(marks, 0, rng, first)
    if context:
        out["pool"] = [[ids[j], float(f"{marks.q[j]:.7g}"), int(marks.matched[0, j])]
                       for j in np.flatnonzero(marks.free & first)]
    return out


def edit(llada: LLaDA21, problem: dict, x: torch.Tensor, n_prompt: int, native: list[int], before: list[int],
         before_correct: bool | None) -> tuple[torch.Tensor, dict]:
    """LLaDA's editor over the answer in x (dlmcw.sampler.self_correct), regraded only if it changed the answer
    (`before`, graded `before_correct`). Changed tokens are counted against the native answer."""
    x, edits, passes, eos = self_correct(
        llada.forward_rows, x, n_prompt, len(native), mask_id=llada.mask_id, eos_id=llada.eos_id,
        block_length=QUALITY["block_length"], editing_threshold=QUALITY["editing_threshold"],
        max_post_steps=QUALITY["max_post_steps"])
    tokens = x[n_prompt : n_prompt + len(native)].tolist()
    correct = before_correct if tokens == before else problem["grade"](llada.decode(tokens))["correct"]
    return x, {"tokens": tokens, "changed": sum(a != b for a, b in zip(tokens, native)), "correct": correct,
               "edits": edits, "passes": passes, "eos_skipped": eos}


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
        old = [json.loads(line) for line in text.splitlines()]
        if any(("native_repaired" in r) != args.repair for r in old):
            raise SystemExit(f"{out} holds rows {'without' if args.repair else 'with'} --repair: use another --out")
        done = {(r["index"], r["pass"], r["tau"]) for r in old}
    settings_list = REPAIR_SETTINGS if args.repair else SETTINGS
    todo = [(r, [s for s in settings_list if (r["index"], *s) not in done]) for r in rows if r["tokens"]]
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
            if args.repair:  # the control: the editor over the unwatermarked answer
                native_edited = edit(llada, problem, x0, n_prompt, r["tokens"], r["tokens"], r["correct"])[1]
                del native_edited["tokens"]
            for pass_, tau in settings:
                t0 = time.time()
                context, gated = pass_ == "masked-context", pass_ == "k1-gated"
                kw = dict(vocab_size=vocab, mask_id=llada.mask_id, eos_id=llada.eos_id, block_length=block,
                          pass_={"masked-context": "masked", "k1-gated": "k1"}.get(pass_, pass_), tau=tau,
                          min_prob=MIN_PROB, gate=QUALITY["editing_threshold"] if gated else None,
                          keep_unmarked=args.repair and not gated, device=x0.device)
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
                    same = detect_text(fp, x, key, nz[key], context, rng)
                    pool = same.pop("pool", None)  # to pool answers counting each context id once
                    shape = detect_text(other_shape, torch.cat([x, eos_block]), key, nz[key], context, rng)
                    marked.append({"key": k, "sweeps": sweeps, "converged": converged, "tokens": tokens,
                                   "changed": sum(a != b for a, b in zip(tokens, r["tokens"])),
                                   "correct": problem["grade"](llada.decode(tokens))["correct"], **same,
                                   "p_other_shape": shape["p"], "matched_other_shape": shape["matched"]})
                    if context:
                        marked[-1]["pool"] = pool
                    if args.repair:
                        fixed, stats = edit(llada, problem, x, n_prompt, r["tokens"], tokens, marked[-1]["correct"])
                        marked[-1]["repaired"] = {**stats, **detect_text(fp, fixed, key, nz[key], context, rng)}
                keep = null.free if first is None else null.free & first
                rec = {"index": r["index"], "id": r["id"], "pass": pass_, "tau": tau, "native_correct": r["correct"],
                       "n_tokens": n, "null_p": [e["p"] for e in nulls], "null_matched": [e["matched"] for e in nulls],
                       "null_expected": round(float(null.q[keep].sum()), 4), "marked": marked,
                       "seconds": round(time.time() - t0, 3)}
                if args.repair:
                    rec["native_repaired"] = native_edited
                f.write(json.dumps(rec) + "\n")
                f.flush()
                print(f"{r['id']} {pass_} tau={tau} " + "; ".join(
                    f"sweeps {m['sweeps']}{'' if m['converged'] else '!'} changed {m['changed']} correct {m['correct']} "
                    f"{m['bits']:.1f} bits p={m['p']:.2g} (other shape {m['p_other_shape']:.2g})"
                    + (f", edited: {e['edits']} edits, correct {e['correct']} p={e['p']:.2g}" if (e := m.get("repaired")) else "")
                    for m in marked) + f" {rec['seconds']:.0f}s", flush=True)


def pooled_p(rs: list[dict], group, context: bool, rng: np.random.Generator) -> float:
    """One p-value for a group of answers. Keys per answer: Fisher's method over one random key each. One key
    for every answer (context seeds): the match test over all their marks, each context id counted once."""
    if not context:
        return fisher([rs[i]["marked"][rng.integers(len(rs[i]["marked"]))]["p"] for i in group])
    k = rng.integers(len(rs[group[0]]["marked"]))
    pool = [e for i in group for e in rs[i]["marked"][k]["pool"]]
    keep = first_of_each([e[0] for e in pool])
    return match_p(np.array([e[1] for e in pool])[keep], np.array([e[2] for e in pool], dtype=bool)[keep], rng, n=2000)


def pooled_tpr(rs: list[dict], context: bool, rng: np.random.Generator) -> list[str]:
    """TPR at 1% FPR (percent) of 3, 5 and 8 answers pooled, over 2000 random groups each."""
    out = []
    for size in (3, 5, 8):
        if len(rs) < size:
            out.append("-")
            continue
        hits = [pooled_p(rs, rng.choice(len(rs), size, replace=False), context, rng) <= 0.01 for _ in range(2000)]
        out.append(f"{100 * np.mean(hits):.1f}")
    return out


def summarize(paths: list[str], seed: int) -> None:
    recs = [r for p in paths for r in map(json.loads, Path(p).read_text().splitlines())]
    rng = np.random.default_rng(seed)
    if recs and "native_repaired" in recs[0]:
        summarize_repair(recs, rng)
        return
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
        pooled = pooled_tpr(rs, pass_ == "masked-context", rng)
        null = np.array([q for r in rs for q in r["null_p"]])
        observed = statistics.mean(m for r in rs for m in r["null_matched"])
        expected = statistics.mean(r["null_expected"] for r in rs)
        joint = pct(statistics.mean(bool(m["correct"]) and m["p"] <= 0.01 for m in ms)) if graded else "-"
        print(f"| {pass_} | {tau} | {statistics.mean(bits):.2f} / {statistics.median(bits):.2f} | "
              f"{pct(np.mean(p <= 0.01))} / {pct(np.mean(p <= 0.05))} | "
              f"{pct(np.mean(np.array([m['p_other_shape'] for m in ms]) <= 0.01))} | {pct(kept)} | {' / '.join(pooled)} | "
              f"{pct(np.mean(null <= 0.01))} / {pct(np.mean(null <= 0.05))} | {observed:.2f} / {expected:.2f} | {joint} |")


def summarize_repair(recs: list[dict], rng: np.random.Generator) -> None:
    """--repair rows: every watermarked answer before and after LLaDA's editor, and the native answer after it."""
    pct = lambda x: f"{100 * x:.1f}"  # noqa: E731
    mean = statistics.mean
    graded = recs[0]["native_correct"] is not None
    print("Self-correction after the watermark: pass@1 of the native answers, of the native answers after LLaDA's\n"
          "editor (the control), and of every watermarked answer (one per key) before and after the editor; tokens\n"
          "that differ from the native answer; the editor's edits per answer; answers where it proposed EOS, which\n"
          "is not written. \"Fixed\": of the answers the watermark broke, the share that pass after editing.\n")
    print("| pass | tau | answers | native pass@1 | native, edited | watermarked | watermarked, edited | "
          "right to wrong: watermarked / edited | fixed | changed tokens: watermarked / edited | "
          "edits: native / watermarked | EOS skipped | converged |")
    print("| --- | ---: |" + " ---: |" * 11)
    table = []
    for pass_, tau in REPAIR_SETTINGS:
        rs = [r for r in recs if (r["pass"], r["tau"]) == (pass_, tau)]
        if not rs:
            continue
        pairs = [(r["native_correct"], m) for r in rs for m in r["marked"]]
        ms = [m for _, m in pairs]
        es = [m["repaired"] for m in ms]
        quality = "- | - | - | - | - | -"
        if graded:
            broken = [m["repaired"]["correct"] for c, m in pairs if c and not m["correct"]]
            quality = " | ".join([pct(mean(r["native_correct"] for r in rs)),
                                  pct(mean(r["native_repaired"]["correct"] for r in rs)),
                                  pct(mean(m["correct"] for m in ms)), pct(mean(e["correct"] for e in es)),
                                  f"{pct(mean(c and not m['correct'] for c, m in pairs))} / "
                                  f"{pct(mean(c and not m['repaired']['correct'] for c, m in pairs))}",
                                  f"{pct(mean(broken))} of {len(broken)}" if broken else "-"])
        print(f"| {pass_} | {tau} | {len(rs)} | {quality} | "
              f"{mean(m['changed'] for m in ms):.2f} / {mean(e['changed'] for e in es):.2f} | "
              f"{mean(r['native_repaired']['edits'] for r in rs):.2f} / {mean(e['edits'] for e in es):.2f} | "
              f"{pct(mean(e['eos_skipped'] > 0 for e in es))} | {pct(mean(m['converged'] for m in ms))} |")
        table.append((pass_, tau, rs, ms, es))
    print("\nDetection before and after the editor: TPR at 1% / 5% FPR per answer, exact null (the native answers\n"
          "under random keys); the median evidence per answer (bits: sum of log2 1/q~ over the matched marks);\n"
          "pooled answers as in the probe summary.\n")
    print("| pass | tau | TPR@1: watermarked / edited | TPR@5, edited | median bits: watermarked / edited | "
          "pooled 3 / 5 / 8, edited: TPR@1 | null FPR@1 / @5 | correct and detected@1: watermarked / edited |")
    print("| --- | ---: |" + " ---: |" * 6)
    for pass_, tau, rs, ms, es in table:
        p, pe = np.array([m["p"] for m in ms]), np.array([e["p"] for e in es])
        bits = f"{statistics.median(m['bits'] for m in ms):.2f} / {statistics.median(e['bits'] for e in es):.2f}"
        pooled = pooled_tpr([{"marked": [m["repaired"] for m in r["marked"]]} for r in rs], pass_ == "masked-context", rng)
        null = np.array([q for r in rs for q in r["null_p"]])
        joint = "-"
        if graded:
            joint = (f"{pct(mean(bool(m['correct']) and m['p'] <= 0.01 for m in ms))} / "
                     f"{pct(mean(bool(e['correct']) and e['p'] <= 0.01 for e in es))}")
        print(f"| {pass_} | {tau} | {pct(np.mean(p <= 0.01))} / {pct(np.mean(pe <= 0.01))} | {pct(np.mean(pe <= 0.05))} | "
              f"{bits} | {' / '.join(pooled)} | {pct(np.mean(null <= 0.01))} / {pct(np.mean(null <= 0.05))} | {joint} |")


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
    ap.add_argument("--repair", action="store_true", help="also run LLaDA's editor over every watermarked answer")
    ap.add_argument("--out", help="JSONL to append to (default: runs/fixed_point/<task>.jsonl, or <task>_repair.jsonl)")
    args = ap.parse_args()
    if args.summarize:
        summarize(args.summarize, args.seed)
        return
    if not args.answers:
        ap.error("--answers is required (or --summarize)")
    args.data = args.data or DEFAULT_DATA[args.task]
    args.out = args.out or f"runs/fixed_point/{args.task}{'_repair' if args.repair else ''}.jsonl"
    run(args)


if __name__ == "__main__":
    main()
