"""Run LLaDA2.1-mini on a benchmark and write one JSON line per (problem, condition).

Tasks: gsm8k (1,319 test questions, answer checked against the gold number), humaneval (164 HumanEval+
problems), mbpp (368 MBPP+ problems) and waterbench (600 open-ended prompts, no right answer; for
detection and fluency). Code is graded by running it on the EvalPlus test inputs: `correct` means it
passes base and plus tests, `correct_base` the original tests only.

Conditions (each with editing off and on; "on" is the model card's quality mode):
  clean_off / clean_on    greedy
  native_off / native_on  T=1, fresh multinomial noise every step (seeded), as the model's own sampler
  ctrl_off / ctrl_on      T=1, keyed Gumbel noise fixed per position, with a control key never detected
  wm_off / wm_on          T=1, keyed Gumbel noise with the detection key
  kgw_off / kgw_on        greedy with the green-list (KGW) watermark of the detection key (--kgw-scheme)
  kgwctrl_off / kgwctrl_on  the same with the control key
  wmedit_on / kgwedit_on  this repo's method (scope "edit", dlmcw.sampler): the unwatermarked draft, then the
                   key picks among near-ties (--near-tie) in editing passes; Gumbel, or a per-position green
                   list (so run with --kgw-scheme position to score every row's kgw_p the same way)
  wmeditctrl_on / kgweditctrl_on  the same with the control key
Watermarked conditions use --scope: "fallback" (the watermark only picks fallback tokens) or "all" (every
decision sees it, as in the published methods); see dlmcw.sampler. --threshold 1.0 commits one token per step.
  clean_on_hfmask  as clean_on, but with the 0/1 mask the model's own generate passes (earlier blocks
                   can see the current one); for comparison with numbers produced by that generate

Shard with --shard/--num-shards to run one process per GPU. Reruns skip rows already in --out, so use a
new --out for each scope / scheme / delta / threshold setting. --batch-size N runs N answers per forward
pass (continuous batching, dlmcw.sampler.generate_batch); rows then finish out of order, and "seconds" is
the time from joining the batch to finishing, so the summary divides it by the batch size.

  python scripts/evaluate.py --task gsm8k --conditions clean_on,clean_off      # -> runs/gsm8k/shard0.jsonl
  python scripts/evaluate.py --task humaneval --conditions wm_off,wm_on --limit 5
  python scripts/evaluate.py --summarize runs/gsm8k/*.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from dataclasses import astuple
from pathlib import Path

from dlmcw import code, gsm8k, waterbench
from dlmcw.kgw import kgw_score, prev_score
from dlmcw.llada import MODEL_ID, QUALITY, LLaDA21
from dlmcw.quality import repeated_words
from dlmcw.sampler import Generation
from dlmcw.watermark import score_tokens

DEFAULT_DATA = {"gsm8k": "data/gsm8k_test.jsonl", "humaneval": "data/HumanEvalPlus.jsonl.gz",
                "mbpp": "data/MbppPlus.jsonl.gz", "waterbench": "data/WaterBench"}
CONDITIONS = {
    "clean_off": dict(editing=False),
    "clean_on": dict(editing=True),
    "native_off": dict(editing=False, temperature=1.0, seed=0),
    "native_on": dict(editing=True, temperature=1.0, seed=0),
    "ctrl_off": dict(editing=False, temperature=1.0, key="control"),
    "ctrl_on": dict(editing=True, temperature=1.0, key="control"),
    "wm_off": dict(editing=False, temperature=1.0, key="detect"),
    "wm_on": dict(editing=True, temperature=1.0, key="detect"),
    "kgw_off": dict(editing=False, kgw_key="detect"),
    "kgw_on": dict(editing=True, kgw_key="detect"),
    "kgwctrl_off": dict(editing=False, kgw_key="control"),
    "kgwctrl_on": dict(editing=True, kgw_key="control"),
    "clean_on_hfmask": dict(editing=True, hf_mask=True),
    "wmedit_on": dict(editing=True, key="detect", watermark_scope="edit"),
    "wmeditctrl_on": dict(editing=True, key="control", watermark_scope="edit"),
    "kgwedit_on": dict(editing=True, kgw_key="detect", kgw_scheme="position", watermark_scope="edit"),
    "kgweditctrl_on": dict(editing=True, kgw_key="control", kgw_scheme="position", watermark_scope="edit"),
}


def load_problems(task: str, path: str) -> list[dict]:
    """Each problem has an id, a user prompt and a grade(text) -> dict of result fields."""
    if task == "waterbench":
        return [{**r, "grade": lambda text: {"correct": None}} for r in waterbench.load_prompts(path)]
    if task == "gsm8k":
        return [{"id": i, "prompt": r["question"] + gsm8k.PROMPT_SUFFIX,
                 "grade": lambda text, gold=r["answer"]: {"gold": gold, "correct": gsm8k.is_correct(text, gold)}}
                for i, r in enumerate(gsm8k.load_test(path))]

    def grade_code(text, t):
        base, plus, reason = code.grade(text, t)
        return {"correct": plus, "correct_base": base, "reason": reason}

    return [{"id": t["id"], "prompt": t["prompt"], "grade": lambda text, t=t: grade_code(text, t)}
            for t in code.load_tasks(task, path)]


def run(args: argparse.Namespace) -> None:
    conditions = args.conditions.split(",")
    unknown = set(conditions) - set(CONDITIONS)
    if unknown:
        raise SystemExit(f"unknown conditions {sorted(unknown)}; choose from {list(CONDITIONS)}")
    key = args.key.encode()
    keys = {"detect": key, "control": args.control_key.encode()}
    if keys["detect"] == keys["control"]:
        raise SystemExit("--key and --control-key must differ")

    problems = load_problems(args.task, args.data)
    indices = [i for i in range(len(problems)) if i % args.num_shards == args.shard]
    if args.limit:
        indices = indices[: args.limit]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        text = out.read_text()
        if not text.endswith("\n"):  # killed mid-write (e.g. at the job's time limit): drop the partial row
            text = text[: text.rfind("\n") + 1]
            out.write_text(text)
        done = {(r["index"], r["condition"]) for r in map(json.loads, text.splitlines())}

    def settings(i: int, cond: str) -> dict:
        kw = dict(CONDITIONS[cond], gen_length=args.gen_length)
        if "key" in kw:
            kw.update(key=keys[kw["key"]])
            kw.setdefault("watermark_scope", args.scope)
        if "kgw_key" in kw:
            kw.update(kgw_key=keys[kw["kgw_key"]], kgw_delta=args.kgw_delta, kgw_gamma=args.kgw_gamma)
            kw.setdefault("kgw_scheme", args.kgw_scheme)
            kw.setdefault("watermark_scope", args.scope)
        if kw.get("watermark_scope") == "edit":
            kw.update(near_tie=args.near_tie, mark_passes=args.mark_passes)
        if args.threshold is not None:
            kw["threshold"] = args.threshold
        if "seed" in kw:
            kw["seed"] = args.seed * 100003 + i  # a different native draw for every problem
        return kw

    todo = [(i, cond) for i in indices for cond in conditions if (i, cond) not in done]
    llada = LLaDA21(args.model_dir, device=args.device, dtype=args.dtype)
    vocab = llada.model.config.vocab_size

    def record(i: int, cond: str, kw: dict, gen: Generation, seconds: float) -> dict:
        problem = problems[i]
        text = llada.decode(gen.tokens)
        scheme = kw.get("kgw_scheme", args.kgw_scheme)
        kgw_detect = prev_score if scheme == "prev" else kgw_score
        return {
            "index": i,
            "id": problem["id"],
            "condition": cond,
            "scope": kw.get("watermark_scope", args.scope), "kgw_scheme": scheme, "kgw_delta": args.kgw_delta,
            "near_tie": kw.get("near_tie"),
            "threshold": kw.get("threshold", QUALITY["threshold"]),
            **problem["grade"](text),
            "n_tokens": len(gen.tokens),
            "hit_eos": gen.hit_eos,
            "n_forward": gen.n_forward,
            "n_visible_edits": len(gen.visible_edits),
            "repeats": repeated_words(text),
            # position, old, new, forward, old_probability, new_probability, entropy, post_refinement
            "edits": [list(astuple(e)) for e in gen.edits],
            "n_swaps_kept": sum(s.kept for s in gen.swaps),
            "swaps": [list(astuple(s)) for s in gen.swaps],  # position, old, new, forward, kept
            "p_value": score_tokens(gen.tokens, key, vocab).p_value,
            "kgw_p": kgw_detect(gen.tokens, key, vocab, args.kgw_gamma).p_value,
            "seconds": round(seconds, 3),
            "batch_size": args.batch_size,
            "tokens": gen.tokens,
            "text": text,
        }

    def results():
        """(index, condition, settings, Generation, seconds) for every row still to do."""
        if args.batch_size == 1:
            for i, cond in todo:
                kw = settings(i, cond)
                t = time.time()
                gen = llada.generate(problems[i]["prompt"], **kw)
                yield i, cond, kw, gen, time.time() - t
            return
        for hf_mask in (False, True):  # the mask is per forward pass, so batch the two kinds apart
            group = [(i, cond) for i, cond in todo if CONDITIONS[cond].get("hf_mask", False) == hf_mask]
            kws = [{k: v for k, v in settings(i, cond).items() if k != "hf_mask"} for i, cond in group]
            requests = [(problems[i]["prompt"], kw) for (i, _), kw in zip(group, kws)]
            for j, gen, seconds in llada.generate_many(requests, batch_size=args.batch_size, hf_mask=hf_mask):
                yield *group[j], kws[j], gen, seconds

    with out.open("a") as f:
        for i, cond, kw, gen, seconds in results():
            rec = record(i, cond, kw, gen, seconds)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(f"{rec['id']} {cond} correct={rec['correct']} edits={len(gen.edits)} "
                  f"fwd={gen.n_forward} {rec['seconds']:.1f}s", flush=True)


def summarize(paths: list[str]) -> None:
    by_cond = defaultdict(list)
    for p in paths:
        for r in map(json.loads, Path(p).read_text().splitlines()):
            by_cond[r["condition"]].append(r)
    print("| condition | n | accuracy | 95% CI | base | no EOS | visible edits | repeats | mean fwd | "
          "kept swaps | Gumbel p<0.01 | KGW p<0.01 | s/problem |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for cond, rs in by_cond.items():
        n = len(rs)
        if rs[0]["correct"] is None:  # waterbench: no right answer
            acc_cols = "- | - | -"
        else:
            acc = sum(r["correct"] for r in rs) / n
            base = f"{100 * sum(r['correct_base'] for r in rs) / n:.2f}" if "correct_base" in rs[0] else "-"
            acc_cols = f"{100 * acc:.2f} | ±{196 * math.sqrt(acc * (1 - acc) / n):.2f} | {base}"
        print(
            f"| {cond} | {n} | {acc_cols} | {sum(not r['hit_eos'] for r in rs)} | "
            f"{sum(r['n_visible_edits'] for r in rs) / n:.2f} | {sum(r['repeats'] for r in rs) / n:.2f} | {sum(r['n_forward'] for r in rs) / n:.1f} | "
            f"{sum(r.get('n_swaps_kept', 0) for r in rs) / n:.1f} | "
            f"{sum(r['p_value'] < 0.01 for r in rs) / n:.3f} | {sum(r.get('kgw_p', 1) < 0.01 for r in rs) / n:.3f} | "
            f"{sum(r['seconds'] / r.get('batch_size', 1) for r in rs) / n:.1f} |"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summarize", nargs="+", metavar="JSONL")
    ap.add_argument("--model-dir", default=MODEL_ID)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--task", choices=["gsm8k", "humaneval", "mbpp", "waterbench"], default="gsm8k")
    ap.add_argument("--data", help="task data file; downloaded there if missing (default: data/<official name>)")
    ap.add_argument("--conditions", default="clean_on,clean_off")
    ap.add_argument("--key", default="wm-key-0",
                    help="detection key; p_value (Gumbel) and kgw_p (green list) are always scored with it")
    ap.add_argument("--control-key", default="control-key-0")
    ap.add_argument("--kgw-delta", type=float, default=2.0, help="green-list logit bias")
    ap.add_argument("--kgw-gamma", type=float, default=0.25, help="green fraction of the vocabulary")
    ap.add_argument("--kgw-scheme", choices=["position", "prev"], default="position",
                    help="green list keyed on the position, or on the previous token (Gloaguen et al.)")
    ap.add_argument("--scope", choices=["fallback", "all"], default="fallback",
                    help="which decoding decisions the watermark affects (dlmcw.sampler)")
    ap.add_argument("--threshold", type=float, help="commit threshold (default: the model card's 0.7)")
    ap.add_argument("--near-tie", type=float, default=0.5,
                    help='scope "edit": a near-tie has at least this times the top token\'s probability')
    ap.add_argument("--mark-passes", type=int, default=8, help='scope "edit": max watermarking passes per block')
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gen-length", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=1, help="answers per forward pass (1 = one at a time)")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="max problems in this shard (0 = all)")
    ap.add_argument("--out", help="JSONL to append to (default: runs/<task>/shard<shard>.jsonl)")
    args = ap.parse_args()
    args.data = args.data or DEFAULT_DATA[args.task]
    args.out = args.out or f"runs/{args.task}/shard{args.shard}.jsonl"
    if args.batch_size < 1:
        ap.error("--batch-size must be >= 1")
    if args.summarize:
        summarize(args.summarize)
    else:
        run(args)


if __name__ == "__main__":
    main()
