"""The two neural models, run on the CPU with ONNX Runtime (no PyTorch needed)."""

from __future__ import annotations

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

EMBEDDER = "Xenova/bge-small-en-v1.5"
RERANKER = "Xenova/ms-marco-MiniLM-L-6-v2"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # from the BGE model card


class _OnnxModel:
    def __init__(self, repo: str, max_tokens: int):
        self.tokenizer = Tokenizer.from_file(hf_hub_download(repo, "tokenizer.json"))
        self.tokenizer.enable_truncation(max_tokens)
        self.tokenizer.enable_padding()
        self.session = ort.InferenceSession(
            hf_hub_download(repo, "onnx/model.onnx"), providers=["CPUExecutionProvider"]
        )
        self.inputs = {i.name for i in self.session.get_inputs()}

    def run(self, batch: list) -> np.ndarray:
        encoded = self.tokenizer.encode_batch(batch)
        feed = {
            "input_ids": np.array([e.ids for e in encoded], dtype=np.int64),
            "attention_mask": np.array([e.attention_mask for e in encoded], dtype=np.int64),
            "token_type_ids": np.array([e.type_ids for e in encoded], dtype=np.int64),
        }
        return self.session.run(None, {k: v for k, v in feed.items() if k in self.inputs})[0]


def _in_length_order(items: list, length, run, batch_size: int) -> np.ndarray:
    """Batch items of similar length together, so little time goes on padding."""
    order = sorted(range(len(items)), key=lambda i: length(items[i]))
    out = [run([items[i] for i in order[s : s + batch_size]]) for s in range(0, len(order), batch_size)]
    result = np.concatenate(out)
    restored = np.empty_like(result)
    restored[order] = result
    return restored


class Embedder:
    """Turns text into vectors whose dot product measures similarity of meaning."""

    def __init__(self):
        self.model = _OnnxModel(EMBEDDER, max_tokens=384)

    def _embed(self, texts: list[str]) -> np.ndarray:
        def run(batch):
            vectors = self.model.run(batch)[:, 0]  # BGE uses the first token
            return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

        return _in_length_order(texts, len, run, batch_size=32)

    def passages(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts)

    def question(self, text: str) -> np.ndarray:
        return self._embed([QUERY_PREFIX + text])[0]


class Reranker:
    """Reads the question and a passage together and scores how well the passage answers it."""

    def __init__(self):
        self.model = _OnnxModel(RERANKER, max_tokens=512)

    def scores(self, question: str, texts: list[str]) -> np.ndarray:
        pairs = [(question, t) for t in texts]
        return _in_length_order(pairs, lambda p: len(p[1]), lambda b: self.model.run(b)[:, 0], batch_size=16)
