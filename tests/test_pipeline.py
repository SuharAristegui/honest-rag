"""The models are replaced by simple fakes, so these tests need no download."""

import numpy as np
import pytest

from honest_rag import pipeline
from honest_rag.documents import Passage
from honest_rag.llm import build_messages
from honest_rag.pipeline import REFUSAL, HonestRAG, check_citations
from honest_rag.search import tokenize


class FakeEmbedder:
    calls = 0

    def passages(self, texts):
        FakeEmbedder.calls += 1
        return np.ones((len(texts), 2)) / np.sqrt(2)

    def question(self, text):
        return np.ones(2) / np.sqrt(2)


class FakeReranker:
    """Score = number of shared words, minus one."""

    def scores(self, question, texts):
        words = set(tokenize(question))
        return np.array([len(words & set(tokenize(t))) - 1.0 for t in texts])


PASSAGES = [
    Passage("Cats sleep a lot. Cats sleep sixteen hours per day.", "cats.md", "Sleep"),
    Passage("Dogs like long walks.", "dogs.md", ""),
]


@pytest.fixture
def rag(monkeypatch):
    monkeypatch.setattr(pipeline, "Embedder", FakeEmbedder)
    monkeypatch.setattr(pipeline, "Reranker", FakeReranker)
    return HonestRAG(PASSAGES, threshold=0.5)


def test_answers_with_the_best_sentence_and_its_source(rag):
    answer = rag.ask("How many hours per day do cats sleep?")
    assert answer.answered
    assert answer.text == "Cats sleep sixteen hours per day. [1]"
    assert answer.sources[0].passage.citation == "cats.md, Sleep"


def test_refuses_without_calling_the_llm(rag, monkeypatch):
    monkeypatch.setattr(pipeline, "ask_llm", lambda *a: pytest.fail("the LLM was called"))
    answer = rag.ask("Who won the World Cup?", llm="any")
    assert not answer.answered and answer.text == REFUSAL


def test_llm_can_also_refuse(rag, monkeypatch):
    monkeypatch.setattr(pipeline, "ask_llm", lambda *a: "NOT FOUND")
    assert not rag.ask("How many hours per day do cats sleep?", llm="any").answered


def test_empty_question_is_an_error(rag):
    with pytest.raises(ValueError):
        rag.ask("  ")


def test_vectors_are_reused_until_a_document_changes(rag, tmp_path):
    FakeEmbedder.calls = 0
    HonestRAG(PASSAGES, cache=tmp_path)
    HonestRAG(PASSAGES, cache=tmp_path)
    assert FakeEmbedder.calls == 1
    HonestRAG([*PASSAGES, Passage("New", "new.md", "")], cache=tmp_path)
    assert FakeEmbedder.calls == 2


def test_citation_check():
    assert check_citations("True [1]. Also true [2, 3].", 3) == ""
    assert "no source" in check_citations("Trust me.", 3)
    assert "[7]" in check_citations("True [1]. Invented [7].", 3)


def test_prompt_numbers_the_sources():
    prompt = build_messages("Why?", PASSAGES)[1]["content"]
    assert "[1] (cats.md, Sleep)" in prompt and "[2] (dogs.md)" in prompt
