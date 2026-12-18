"""Build the benchmark from SQuAD 2.0 and run every search method on it.

The document collection is the Wikipedia paragraphs of 200 SQuAD training articles and
all 35 development articles, except the articles that are left out on purpose. Questions
about those articles have no answer in the collection, so the right behaviour is to
refuse them.

    validation  questions from the SQuAD train file, used to choose the threshold
    test        questions from the SQuAD dev file, used only for the final results

Usage: python eval/benchmark.py      (about one hour on 2 slow CPU cores)
"""

from __future__ import annotations

import json
import random
import time
import urllib.request
from pathlib import Path

import numpy as np

from honest_rag.models import Embedder, Reranker
from honest_rag.pipeline import CANDIDATES
from honest_rag.search import BM25, merge_rankings, top

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
URL = "https://raw.githubusercontent.com/rajpurkar/SQuAD-explorer/master/dataset/{}-v2.0.json"
TRAIN_ARTICLES = 200
SIZES = {
    "validation": {"answerable": 350, "missing article": 350, "trick": 0},
    "test": {"answerable": 600, "missing article": 400, "trick": 300},
}


def load(split: str) -> list[dict]:
    file = DATA / f"{split}-v2.0.json"
    if not file.exists():
        DATA.mkdir(exist_ok=True)
        urllib.request.urlretrieve(URL.format(split), file)
    return json.loads(file.read_text(encoding="utf-8"))["data"]


def build() -> tuple[list[str], list[dict]]:
    """Return the passages and the questions, each with the index of its passage."""
    rng = random.Random(7)
    passages: list[str] = []
    questions: list[dict] = []
    for split, name in (("train", "validation"), ("dev", "test")):
        articles = load(split)
        if split == "train":
            articles = rng.sample(articles, TRAIN_ARTICLES)
        left_out = {a["title"] for a in rng.sample(articles, len(articles) // 4)}
        pools: dict[str, list[dict]] = {kind: [] for kind in SIZES[name]}
        for article in articles:
            missing = article["title"] in left_out
            for paragraph in article["paragraphs"]:
                if not missing:
                    passages.append(paragraph["context"])
                for qa in paragraph["qas"]:
                    item = {
                        "split": name,
                        "article": article["title"],
                        "question": qa["question"].strip(),
                        "gold": None if missing else len(passages) - 1,
                        "answers": [] if qa["is_impossible"] else sorted({a["text"] for a in qa["answers"]}),
                    }
                    if qa["is_impossible"]:
                        if not missing:
                            pools["trick"].append(item)
                    else:
                        pools["missing article" if missing else "answerable"].append(item)
        for kind, size in SIZES[name].items():
            questions += [{**q, "kind": kind} for q in rng.sample(pools[kind], size)]
    return passages, questions


def rank_of(gold: int | None, ranking: np.ndarray) -> int | None:
    hits = np.flatnonzero(ranking == gold) if gold is not None else []
    return int(hits[0]) + 1 if len(hits) else None


def main() -> None:
    passages, questions = build()
    print(f"{len(passages):,} passages, {len(questions):,} questions")
    embedder, reranker, bm25 = Embedder(), Reranker(), BM25(passages)
    cache = DATA / "vectors.npy"
    if not cache.exists():
        np.save(cache, embedder.passages(passages))
    vectors = np.load(cache)
    assert len(vectors) == len(passages), "Delete data/vectors.npy and run again"

    started = time.time()
    for n, q in enumerate(questions, 1):
        times = {}
        t = time.perf_counter()
        word_scores = bm25.scores(q["question"])
        by_words = top(word_scores, CANDIDATES)
        times["keywords"] = time.perf_counter() - t
        t = time.perf_counter()
        similarity = vectors @ embedder.question(q["question"])
        by_meaning = top(similarity, CANDIDATES)
        times["vectors"] = time.perf_counter() - t
        merged = merge_rankings([by_words, by_meaning])[:CANDIDATES]
        t = time.perf_counter()
        scores = reranker.scores(q["question"], [passages[i] for i in merged])
        times["reranker"] = time.perf_counter() - t
        reranked = merged[np.argsort(-scores)]
        q["ranks"] = {
            "Keywords (BM25)": rank_of(q["gold"], by_words),
            "Vectors (BGE)": rank_of(q["gold"], by_meaning),
            "Both, merged": rank_of(q["gold"], merged),
            "Both + reranker": rank_of(q["gold"], reranked),
        }
        q["signals"] = {
            "Keywords (BM25)": float(word_scores.max()),
            "Vectors (BGE)": float(similarity.max()),
            "Reranker": float(scores.max()),
        }
        q["top_passage"] = int(reranked[0])
        q["ms"] = {k: round(v * 1000, 1) for k, v in times.items()}
        if n % 250 == 0:
            print(f"{n}/{len(questions)} questions, {time.time() - started:.0f} s", flush=True)
    (DATA / "runs.json").write_text(json.dumps(questions, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
