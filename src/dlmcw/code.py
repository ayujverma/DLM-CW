"""HumanEval+ and MBPP+ (EvalPlus) loading and execution-based grading.

A completion passes if its function returns the same outputs as the canonical solution on every test
input (floats within the task's atol), run in a separate Python process with CPU, memory and wall-clock
limits. `grade` reports base (original HumanEval/MBPP tests) and plus (base + EvalPlus tests) separately.
Adapted from the llada-span-repair verifier.

EvalPlus stores inputs as JSON, so tuples arrive as lists and complex numbers as strings. For the 10 MBPP+
tasks in BROKEN_MBPP the canonical solution fails this harness against itself (type errors on such inputs,
timeouts, or re.Match results that only compare by identity), so they are dropped: 368 MBPP+ tasks remain.
"""

from __future__ import annotations

import gzip
import json
import math
import os
import re
import secrets
import signal
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

URLS = {
    "humaneval": "https://github.com/evalplus/humanevalplus_release/releases/download/v0.1.10/HumanEvalPlus.jsonl.gz",
    "mbpp": "https://github.com/evalplus/mbppplus_release/releases/download/v0.2.0/MbppPlus.jsonl.gz",
}
BROKEN_MBPP = {"Mbpp/106", "Mbpp/124", "Mbpp/252", "Mbpp/255", "Mbpp/580", "Mbpp/599", "Mbpp/720", "Mbpp/737",
               "Mbpp/787", "Mbpp/794"}
_FENCE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def load_tasks(dataset: str, path: str | Path) -> list[dict]:
    """Rows with id, prompt (chat message), entry_point, reference code, test inputs and atol."""
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URLS[dataset], path)
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for raw in map(json.loads, filter(str.strip, f)):
            if raw["task_id"] in BROKEN_MBPP:
                continue
            entry = raw["entry_point"]
            if dataset == "humaneval":
                prompt = (f"Complete the following Python function `{entry}`. Return the complete function "
                          f"in a ```python``` block.\n\n```python\n{raw['prompt'].rstrip()}\n```")
                reference, prefix = raw["prompt"] + raw["canonical_solution"], raw["prompt"]
            else:
                prompt = (f"{raw['prompt'].strip()}\nDefine a Python function `{entry}`. "
                          f"Return it in a ```python``` block.")
                reference, prefix = raw["canonical_solution"], ""
            rows.append({
                "id": raw["task_id"], "prompt": prompt, "entry_point": entry, "reference": reference,
                "prefix": prefix, "inputs": list(raw["base_input"]) + list(raw["plus_input"]),
                "n_base": len(raw["base_input"]),
                "atol": float(raw.get("atol") or 0),
            })
    return rows


def extract_code(text: str, entry_point: str) -> str:
    """The fenced block defining `entry_point`, else the first fenced block, else the whole text."""
    blocks = _FENCE.findall(text)
    for block in blocks:
        if f"def {entry_point}" in block:
            return block
    return blocks[0] if blocks else text


_HARNESS = r"""
import copy, json, math, resource, sys

def equal(a, b, atol):
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, float) or isinstance(b, float):
        if not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
            return False
        if math.isnan(a) and math.isnan(b):
            return True
        if math.isinf(a) or math.isinf(b):
            return a == b
        return abs(a - b) <= max(atol, 1e-6)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(equal(x, y, atol) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(equal(a[k], b[k], atol) for k in a)
    return a == b

p = json.loads(sys.stdin.read())
resource.setrlimit(resource.RLIMIT_CPU, (p["cpu_s"], p["cpu_s"]))
try:
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
except (ValueError, OSError):
    pass  # macOS does not support RLIMIT_AS
cand, ref = {}, {}
try:
    exec(compile(p["candidate"], "<candidate>", "exec"), cand)
    fn = cand[p["entry_point"]]
except BaseException as e:
    print(json.dumps({"nonce": p["nonce"], "passed": False, "reason": "load:" + type(e).__name__})); sys.exit()
exec(compile(p["reference"], "<reference>", "exec"), ref)
for i, args in enumerate(p["inputs"]):
    if i == p["n_base"]:
        print(json.dumps({"nonce": p["nonce"], "base_passed": True}), flush=True)
    try:
        expected = ref[p["entry_point"]](*copy.deepcopy(args))
        got = fn(*copy.deepcopy(args))
    except BaseException as e:
        print(json.dumps({"nonce": p["nonce"], "passed": False, "reason": f"error@{i}:" + type(e).__name__}))
        sys.exit()
    if not equal(got, expected, p["atol"]):
        print(json.dumps({"nonce": p["nonce"], "passed": False, "reason": f"wrong@{i}"})); sys.exit()
print(json.dumps({"nonce": p["nonce"], "passed": True, "reason": "ok"}))
"""


def grade(text: str, task: dict, timeout_s: float = 20.0) -> tuple[bool, bool, str]:
    """Run the extracted code against the task's tests. Returns (passed_base, passed_plus, reason)."""
    code = extract_code(text, task["entry_point"])
    if task["prefix"] and f"def {task['entry_point']}" not in code:
        code = task["prefix"] + code  # completion of the body only
    nonce = secrets.token_hex(8)  # so the candidate's own prints cannot pose as results
    payload = json.dumps({"candidate": code, "reference": task["reference"], "entry_point": task["entry_point"],
                          "inputs": task["inputs"], "n_base": task["n_base"], "atol": task["atol"],
                          "cpu_s": math.ceil(timeout_s), "nonce": nonce})
    with tempfile.TemporaryDirectory() as tmp:
        try:
            proc = subprocess.run([sys.executable, "-I", "-c", _HARNESS], input=payload, capture_output=True,
                                  text=True, timeout=timeout_s, cwd=tmp,
                                  env={"PATH": os.environ.get("PATH", ""), "PYTHONNOUSERSITE": "1"})
            out = proc.stdout
            killed = proc.returncode in (-signal.SIGXCPU, -signal.SIGKILL)  # CPU limit
            reason = "timeout" if killed else f"exit{proc.returncode}"
        except subprocess.TimeoutExpired as e:
            out, reason = e.stdout or "", "timeout"
    if isinstance(out, bytes):
        out = out.decode(errors="replace")
    results = []
    for line in out.splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(r, dict) and r.get("nonce") == nonce:
            results.append(r)
    base = any(r.get("base_passed") for r in results)
    final = next((r for r in reversed(results) if "passed" in r), None)
    if final is None:
        return base, False, reason
    if final["passed"]:
        return True, True, "ok"
    return base, False, final["reason"]
