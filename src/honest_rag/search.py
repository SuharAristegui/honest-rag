"""Find passages: keyword search, vector search, and a way to merge both."""

from __future__ import annotations

import re
from collections import Counter

import numpy as np
from scipy.sparse import csc_matrix

STOPWORDS = frozenset(
    "a an and are as at be by did do does for from had has have how in is it its of on or that the "
    "this to was were what when where which who whom whose why will with".split()
)


def tokenize(text: str) -> list[str]:
    """Lower-case words without stop words, with plural endings removed."""
    words = re.findall(r"[a-z0-9_]+", text.lower())
    return [_singular(w) for w in words if w not in STOPWORDS]


def _singular(word: str) -> str:
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


class BM25:
    """Okapi BM25. Term weights are computed once, so a search only adds up columns."""

    def __init__(self, texts: list[str], k1: float = 1.2, b: float = 0.75):
        counts = [Counter(tokenize(t)) for t in texts]
        lengths = np.array([sum(c.values()) for c in counts], dtype=np.float64)
        mean_length = max(lengths.mean(), 1.0)
        self.vocabulary: dict[str, int] = {}
        rows, columns, frequencies = [], [], []
        for row, count in enumerate(counts):
            for word, n in count.items():
                rows.append(row)
                columns.append(self.vocabulary.setdefault(word, len(self.vocabulary)))
                frequencies.append(n)
        rows, columns = np.array(rows, dtype=int), np.array(columns, dtype=int)
        tf = np.array(frequencies, dtype=np.float64)
        n_docs = len(texts)
        df = np.bincount(columns, minlength=len(self.vocabulary))
        idf = np.log(1 + (n_docs - df + 0.5) / (df + 0.5))
        weights = idf[columns] * tf * (k1 + 1) / (tf + k1 * (1 - b + b * lengths[rows] / mean_length))
        self.matrix = csc_matrix((weights, (rows, columns)), shape=(n_docs, len(self.vocabulary)))

    def scores(self, question: str) -> np.ndarray:
        columns = [self.vocabulary[w] for w in set(tokenize(question)) if w in self.vocabulary]
        if not columns:
            return np.zeros(self.matrix.shape[0])
        return np.asarray(self.matrix[:, columns].sum(axis=1)).ravel()


def top(scores: np.ndarray, k: int) -> np.ndarray:
    k = min(k, len(scores))
    best = np.argpartition(-scores, k - 1)[:k]
    return best[np.argsort(-scores[best], kind="stable")]


def merge_rankings(rankings: list[np.ndarray], k: int = 60) -> np.ndarray:
    """Reciprocal rank fusion.

    BM25 scores and cosine similarities are on different scales, so this adds
    1 / (k + rank) instead of the scores. k = 60 is the value of the original paper.
    """
    total: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, 1):
            total[int(item)] = total.get(int(item), 0.0) + 1 / (k + rank)
    return np.array(sorted(total, key=lambda i: -total[i]), dtype=int)
