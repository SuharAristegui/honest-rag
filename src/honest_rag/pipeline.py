"""The full path from a question to an answer with sources, or to a refusal."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .documents import Passage, load_folder, split_sentences
from .llm import ask_llm
from .models import EMBEDDER, Embedder, Reranker
from .search import BM25, merge_rankings, top

CANDIDATES = 20  # passages taken from each search, and passages given to the reranker
THRESHOLD = json.loads((Path(__file__).parent / "threshold.json").read_text())["threshold"]
REFUSAL = "I don't know. The documents do not seem to answer this question."


@dataclass
class Result:
    passage: Passage
    score: float


@dataclass
class Answer:
    text: str
    answered: bool
    confidence: float
    sources: list[Result] = field(default_factory=list)
    warning: str = ""


class HonestRAG:
    def __init__(self, passages: list[Passage], cache: Path | None = None, threshold: float = THRESHOLD):
        self.passages = passages
        self.threshold = threshold
        self.embedder, self.reranker = Embedder(), Reranker()
        texts = [p.searchable for p in passages]
        self.bm25 = BM25(texts)
        self.vectors = self._vectors(texts, cache)

    @classmethod
    def from_folder(cls, folder: str | Path, **kwargs) -> HonestRAG:
        kwargs.setdefault("cache", Path(folder) / ".honest_rag")
        return cls(load_folder(folder), **kwargs)

    def _vectors(self, texts: list[str], cache: Path | None) -> np.ndarray:
        """Embed the passages, or reuse the saved vectors if no document has changed."""
        if cache is None:
            return self.embedder.passages(texts)
        key = hashlib.sha256("\0".join([EMBEDDER, *texts]).encode()).hexdigest()[:16]
        file = Path(cache) / f"{key}.npy"
        if file.exists():
            return np.load(file)
        vectors = self.embedder.passages(texts)
        file.parent.mkdir(parents=True, exist_ok=True)
        for old in file.parent.glob("*.npy"):
            old.unlink()
        np.save(file, vectors)
        return vectors

    def search(self, question: str, k: int = 4) -> list[Result]:
        by_words = top(self.bm25.scores(question), CANDIDATES)
        by_meaning = top(self.vectors @ self.embedder.question(question), CANDIDATES)
        candidates = merge_rankings([by_words, by_meaning])[:CANDIDATES]
        scores = self.reranker.scores(question, [self.passages[i].searchable for i in candidates])
        order = np.argsort(-scores)[:k]
        return [Result(self.passages[candidates[i]], float(scores[i])) for i in order]

    def ask(self, question: str, k: int = 4, llm: str | None = None) -> Answer:
        """Answer a question. `llm` is a model name; without it, the answer is a quote."""
        if not question.strip():
            raise ValueError("The question is empty")
        results = self.search(question, k)
        confidence = results[0].score
        if confidence < self.threshold:
            return Answer(REFUSAL, False, confidence, results)
        if llm is None:
            return Answer(self._quote(question, results[0].passage), True, confidence, results)
        text = ask_llm(question, [r.passage for r in results], llm)
        if text.strip().upper().startswith("NOT FOUND"):
            return Answer(REFUSAL, False, confidence, results)
        return Answer(text, True, confidence, results, check_citations(text, len(results)))

    def _quote(self, question: str, passage: Passage) -> str:
        """The sentence of the best passage that answers the question most directly."""
        sentences = split_sentences(passage.text)
        best = int(np.argmax(self.reranker.scores(question, sentences)))
        return f"{sentences[best]} [1]"


def check_citations(text: str, n_sources: int) -> str:
    """Warn when an answer has no citations, or cites a source that does not exist."""
    cited = {int(n) for group in re.findall(r"\[([\d,\s]+)\]", text) for n in re.findall(r"\d+", group)}
    if not cited:
        return "The answer cites no source. Check it against the passages."
    unknown = sorted(n for n in cited if not 1 <= n <= n_sources)
    if unknown:
        return f"The answer cites sources that do not exist: {unknown}."
    return ""
