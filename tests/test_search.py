import math

import numpy as np

from honest_rag.search import BM25, merge_rankings, tokenize, top


def test_tokenize_drops_stopwords_and_plurals():
    assert tokenize("The cities of the Classes and bus") == ["city", "classe", "bus"]


def test_bm25_matches_the_formula():
    texts = ["cat cat dog", "dog", "bird"]
    k1, b, mean = 1.2, 0.75, 5 / 3
    idf = math.log(1 + (3 - 1 + 0.5) / (1 + 0.5))
    expected = idf * 2 * (k1 + 1) / (2 + k1 * (1 - b + b * 3 / mean))
    scores = BM25(texts).scores("cat")
    assert np.allclose(scores, [expected, 0, 0])


def test_unknown_words_score_zero():
    assert not BM25(["cat", "dog"]).scores("zebra").any()


def test_top_is_sorted_and_handles_small_inputs():
    assert top(np.array([1.0, 3.0, 2.0]), 2).tolist() == [1, 2]
    assert top(np.array([1.0, 3.0]), 10).tolist() == [1, 0]


def test_merge_prefers_items_found_by_both_searches():
    assert merge_rankings([np.array([1, 2, 3]), np.array([4, 2, 5])])[0] == 2
