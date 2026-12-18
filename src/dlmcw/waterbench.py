"""WaterBench open-ended prompts (Tu et al., 2024; MIT licence), the detection set of Gloaguen et al. 2025.

Three subsets with their prompt templates: long-form QA (ELI5), finance QA and AlpacaFarm instructions.
These answers have no right or wrong, so they measure detection and fluency, not accuracy.
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

BASE_URL = "https://raw.githubusercontent.com/THU-KEG/WaterBench/main/data/WaterBench"
SUBSETS = {
    "2-1_longform_qa": "You are a helpful assistant, please answer the following question within 300 words:\n"
                       "{context}\n{input}",
    "2-2_finance_qa": "You are a helpful assistant, please answer the following question with financial knowledge "
                      "within 300 words:\n{context}\n{input}",
    "5-1_alpacafarm": "You are a helpful assistant, please answer the following instruction: \n{context}\n{input}",
}


def load_prompts(data_dir: str | Path, per_subset: int = 200) -> list[dict]:
    """The first `per_subset` prompts of each subset, as {id, prompt}. Downloads missing files into data_dir."""
    data_dir = Path(data_dir)
    rows = []
    for name, template in SUBSETS.items():
        path = data_dir / f"{name}.jsonl"
        if not path.exists():
            data_dir.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(f"{BASE_URL}/{name}.jsonl", path)
        lines = [line for line in path.read_text().splitlines() if line.strip()][:per_subset]
        for i, raw in enumerate(map(json.loads, lines)):
            prompt = template.format(context=raw.get("context", ""), input=raw["input"])
            rows.append({"id": f"{name}/{i}", "prompt": prompt})
    return rows
