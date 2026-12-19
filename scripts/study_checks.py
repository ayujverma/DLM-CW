"""Breakdowns of a finished study run that its summaries don't print (standard library only, so it runs on a
login node with the system python3):

  probe    per setting: answers the watermark left unchanged, how many of those still turned from passing to
           failing (should be 0: anything else is a grading problem, not the watermark), the share of changed,
           natively passing answers that stopped passing, and the share of changed tokens that every key changed
           alike (changes that don't depend on the key, such as unmarked positions set to the masked-view argmax)
  pooling  the masked set seeded by context pooled by Fisher's method, to compare with the other settings'
  stage A  per watermarked condition and detector: the share flagged at 1% FPR among correct and among wrong
           answers, and the oracle's median bits for each

  python3 scripts/study_checks.py $WORK/dlmcw/results/study/humaneval/<job id>
"""

import glob
import json
import math
import random
import statistics
import sys


def rows(folder, pattern):
    return [json.loads(line) for path in sorted(glob.glob(folder + "/" + pattern)) for line in open(path)]


def fisher(ps):
    half = -sum(math.log(p) for p in ps)
    term = total = 1.0
    for j in range(1, len(ps)):
        term *= half / j
        total += term
    return min(1.0, math.exp(-half) * total)


def probe(folder):
    native = {r["index"]: r["tokens"] for r in rows(folder, "all*.jsonl") if r["condition"] == "clean_on"}
    recs = rows(folder, "fixed_point*.jsonl")
    print("| setting | pairs | unchanged | unchanged but right to wrong | changed, natively right: now wrong "
          "| changed tokens alike for every key |\n| --- | ---: | ---: | ---: | ---: | ---: |")
    for setting in sorted({(r["pass"], r["tau"]) for r in recs}):
        n = unchanged = unchanged_broken = changed_right = changed_broken = alike = total = 0
        for r in (r for r in recs if (r["pass"], r["tau"]) == setting):
            diffs = []
            for m in r["marked"]:
                diff = {(j, t) for j, (t, o) in enumerate(zip(m["tokens"], native[r["index"]])) if t != o}
                broken = bool(r["native_correct"]) and not m["correct"]
                n += 1
                unchanged += not diff
                unchanged_broken += broken and not diff
                changed_right += bool(diff) and bool(r["native_correct"])
                changed_broken += broken and bool(diff)
                diffs.append(diff)
            alike += len(set.intersection(*diffs)) * len(diffs)
            total += sum(len(diff) for diff in diffs)
        print("| %s %s | %d | %.1f%% | %d | %.1f%% | %.1f%% |" % (setting[0], setting[1], n, 100.0 * unchanged / n,
              unchanged_broken, 100.0 * changed_broken / max(1, changed_right), 100.0 * alike / max(1, total)))
    context = [r for r in recs if r["pass"] == "masked-context"]
    rng = random.Random(0)
    for size in (3, 5, 8):
        if len(context) >= size:
            hits = [fisher([r["marked"][rng.randrange(len(r["marked"]))]["p"] for r in rng.sample(context, size)])
                    <= 0.01 for _ in range(2000)]
            print("masked-context, %d answers pooled by Fisher's method: TPR@1 %.1f%%" % (size, 100.0 * sum(hits) / 2000))


def stage_a(folder):
    recs = [r for r in rows(folder, "stage_a*.jsonl") if r["watermarked"] and r["correct"] is not None]
    print("\n| condition | scope | detector | flagged at 1%: correct / wrong | oracle bits median: correct / wrong |"
          "\n| --- | --- | --- | ---: | ---: |")
    for cond, scope in sorted({(r["condition"], r["scope"]) for r in recs}):
        group = [r for r in recs if (r["condition"], r["scope"]) == (cond, scope)]
        right, wrong = [r for r in group if r["correct"]], [r for r in group if not r["correct"]]
        median = lambda rs: statistics.median(r["oracle_bits"] for r in rs) if rs else float("nan")  # noqa: E731
        for det in ("plain", "entropy k1", "match k2", "oracle"):
            rate = lambda rs: 100.0 * sum(r["keys"][0].get(det, 1.0) <= 0.01 for r in rs) / max(1, len(rs))  # noqa: E731
            print("| %s | %s | %s | %.1f%% / %.1f%% | %.1f / %.1f |" % (cond, scope, det, rate(right), rate(wrong),
                                                                         median(right), median(wrong)))


if __name__ == "__main__":
    probe(sys.argv[1])
    stage_a(sys.argv[1])
