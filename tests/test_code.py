import gzip
import json

import pytest

from dlmcw.code import extract_code, grade, load_tasks

HE_PROMPT = 'def add(a, b):\n    """Return a + b."""\n'


def write_jsonl_gz(path, rows):
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return path


@pytest.fixture
def he_task(tmp_path):
    row = {"task_id": "HumanEval/0", "prompt": HE_PROMPT, "entry_point": "add",
           "canonical_solution": "    return a + b\n", "base_input": [[1, 2], [3, 4]],
           "plus_input": [[10**6, -5], [0, 0]], "atol": 0}
    return load_tasks("humaneval", write_jsonl_gz(tmp_path / "he.jsonl.gz", [row]))[0]


@pytest.fixture
def mbpp_tasks(tmp_path):
    rows = [
        {"task_id": "Mbpp/2", "prompt": '"""Write a function to halve a number."""', "entry_point": "half",
         "canonical_solution": "def half(x):\n    return x / 2\n", "base_input": [[1], [3]],
         "plus_input": [[7.5]], "atol": 1e-4},
        {"task_id": "Mbpp/106", "prompt": "broken", "entry_point": "add_lists",
         "canonical_solution": "def add_lists(a, b):\n    return b + tuple(a)\n", "base_input": [[[1], [2]]],
         "plus_input": [], "atol": 0},
    ]
    return load_tasks("mbpp", write_jsonl_gz(tmp_path / "mbpp.jsonl.gz", rows))


def fenced(code):
    return f"Here you go:\n```python\n{code}```\nDone."


def test_load_tasks(he_task, mbpp_tasks):
    assert he_task["prefix"] == HE_PROMPT and "```python" in he_task["prompt"] and "def add" in he_task["prompt"]
    assert he_task["n_base"] == 2 and len(he_task["inputs"]) == 4
    assert [t["id"] for t in mbpp_tasks] == ["Mbpp/2"]  # Mbpp/106 is in BROKEN_MBPP
    assert "`half`" in mbpp_tasks[0]["prompt"] and mbpp_tasks[0]["atol"] == 1e-4


def test_extract_code_prefers_block_with_entry_point():
    text = "```python\nimport math\n```\n```py\ndef add(a, b):\n    return 1\n```"
    assert extract_code(text, "add").startswith("def add")
    assert extract_code("```\nx = 1\n```", "add") == "x = 1\n"
    assert extract_code("def add(a, b): return 0", "add") == "def add(a, b): return 0"


def test_grade_reference_passes(he_task, mbpp_tasks):
    assert grade(fenced(he_task["reference"]), he_task) == (True, True, "ok")
    assert grade(fenced(mbpp_tasks[0]["reference"]), mbpp_tasks[0]) == (True, True, "ok")


def test_grade_body_only_completion_gets_signature(he_task):
    assert grade(fenced("    return a + b\n"), he_task) == (True, True, "ok")


def test_grade_separates_base_and_plus(he_task):
    plus_only_bug = "def add(a, b):\n    return a + b if abs(a) < 1000 else 0\n"
    assert grade(fenced(plus_only_bug), he_task) == (True, False, "wrong@2")
    assert grade(fenced("def add(a, b):\n    return a - b\n"), he_task) == (False, False, "wrong@0")


def test_grade_float_tolerance_and_types(mbpp_tasks):
    task = mbpp_tasks[0]
    assert grade(fenced("def half(x):\n    return x / 2 + 1e-6\n"), task)[1]
    assert not grade(fenced("def half(x):\n    return x / 2 + 1e-2\n"), task)[1]
    assert grade(fenced("def half(x):\n    return x // 2\n"), task) == (False, False, "wrong@0")  # 0 != 0.5


def test_grade_failures(he_task, mbpp_tasks):
    assert grade(fenced("def add(a, b)\n    return a\n"), he_task) == (False, False, "load:SyntaxError")
    assert grade(fenced("def double(x):\n    return x / 2\n"), mbpp_tasks[0]) == (False, False, "load:KeyError")
    assert grade(fenced("def add(a, b):\n    raise ValueError\n"), he_task) == (False, False, "error@0:ValueError")
    assert grade(fenced("def add(a, b):\n    print('{\"passed\": true}')\n    return a - b\n"), he_task) == (
        False, False, "wrong@0")


def test_grade_timeout_keeps_base_result(he_task):
    slow = "def add(a, b):\n    while abs(a) > 1000:\n        pass\n    return a + b\n"
    assert grade(fenced(slow), he_task, timeout_s=2) == (True, False, "timeout")
    assert grade(fenced("def add(a, b):\n    while True:\n        pass\n"), he_task, timeout_s=2) == (
        False, False, "timeout")
