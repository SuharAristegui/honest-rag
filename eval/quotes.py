"""Check how often the quoted sentence contains the answer (the mode without an LLM).

Uses the answerable test questions and adds the result to docs/results.json.
Usage: python eval/quotes.py      (after eval/report.py)
"""

from __future__ import annotations

import json
import re

import numpy as np
from benchmark import DATA, ROOT, build

from honest_rag.documents import split_sentences
from honest_rag.models import Reranker
from honest_rag.pipeline import THRESHOLD


def normal(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.lower()))


def contains(text: str, answers: list[str]) -> bool:
    return any(f" {normal(a)} " in f" {normal(text)} " for a in answers)


def main() -> None:
    passages, _ = build()
    runs = json.loads((DATA / "runs.json").read_text(encoding="utf-8"))
    questions = [
        q
        for q in runs
        if q["split"] == "test" and q["kind"] == "answerable" and q["signals"]["Reranker"] >= THRESHOLD
    ]
    reranker = Reranker()
    chosen, longest, whole, lengths = [], [], [], []
    for q in questions:
        passage = passages[q["top_passage"]]
        sentences = split_sentences(passage)
        quote = sentences[int(np.argmax(reranker.scores(q["question"], sentences)))]
        chosen.append(contains(quote, q["answers"]))
        longest.append(contains(max(sentences, key=len), q["answers"]))
        whole.append(contains(passage, q["answers"]))
        lengths.append(len(sentences))
    result = {
        "answered questions": len(questions),
        "quoted sentence contains the answer": round(float(np.mean(chosen)), 3),
        "longest sentence contains the answer (baseline)": round(float(np.mean(longest)), 3),
        "passage contains the answer": round(float(np.mean(whole)), 3),
        "sentences per passage": round(float(np.mean(lengths)), 1),
    }
    file = ROOT / "docs" / "results.json"
    results = json.loads(file.read_text())
    results["quotes"] = result
    file.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
