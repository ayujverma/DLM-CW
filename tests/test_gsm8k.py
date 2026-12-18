import json

from dlmcw.gsm8k import extract_answer, is_correct, load_test


def test_extract_prefers_boxed():
    assert extract_answer("so 3 + 4 = 7, answer \\boxed{7}. Check: 12") == "7"
    assert extract_answer("total is $1,234.") == "1234"
    assert extract_answer("no digits") is None


def test_is_correct_compares_numbers():
    assert is_correct("\\boxed{18.0}", "18")
    assert not is_correct("\\boxed{17}", "18")


def test_load_test_parses_gold(tmp_path):
    p = tmp_path / "test.jsonl"
    p.write_text(json.dumps({"question": "q?", "answer": "work\n#### 1,000"}) + "\n")
    assert load_test(p) == [{"question": "q?", "answer": "1000"}]
