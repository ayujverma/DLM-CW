"""GSM8K test set loading and answer checking."""

from __future__ import annotations

import json
import re
import urllib.request
from pathlib import Path

TEST_URL = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"
PROMPT_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."


def load_test(path: str | Path) -> list[dict]:
    """Rows with 'question' and numeric 'answer'. Downloads the official test.jsonl if `path` is missing."""
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(TEST_URL, path)
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [{"question": r["question"], "answer": _number(r["answer"].split("####")[-1])} for r in rows]


def extract_answer(text: str) -> str | None:
    """The last \\boxed{...} value, else the last number in the text."""
    boxed = re.findall(r"\\boxed\{([^{}]*)\}", text)
    candidates = boxed if boxed else re.findall(r"-?[\d,]*\.?\d+", text)
    return _number(candidates[-1]) if candidates else None


def is_correct(text: str, gold: str) -> bool:
    pred = extract_answer(text)
    if pred is None:
        return False
    try:
        return abs(float(pred) - float(gold)) < 1e-6
    except ValueError:
        return False


def _number(s: str) -> str:
    s = s.strip().replace(",", "").replace("$", "").rstrip(".")
    m = re.search(r"-?\d*\.?\d+", s)
    return m.group(0) if m else s
