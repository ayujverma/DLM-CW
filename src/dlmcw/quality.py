"""Text checks that a right/wrong grader misses."""

from __future__ import annotations

import re
import string

_GLUED = re.compile(r"\b([A-Za-z]{2,})\1\b")


def repeated_words(text: str) -> int:
    """Immediate repeats of a word or 2-3 word phrase: "her her", "every morning every morning", "TotalTotal".

    Only whitespace-separated chunks that contain a letter can start a repeat, so numbers ("80,000",
    "0 0") and symbols do not count. Some repeats are legitimate ("had had"); compare across conditions.
    """
    chunks = [c.strip(string.punctuation).lower() or c for c in text.split()]  # "sprint**:" -> "sprint"
    count = len(_GLUED.findall(text))
    for i, chunk in enumerate(chunks):
        if any(c.isalpha() for c in chunk):
            count += any(i >= n and chunks[i - n : i] == chunks[i : i + n] for n in (1, 2, 3))
    return count
