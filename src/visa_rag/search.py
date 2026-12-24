"""Lexical + semantic search, fused, then re-ranked. All models are small quantised ONNX files."""

import hashlib
import math
import re
from collections import Counter
from typing import Literal

import numpy as np
from fastembed import TextEmbedding
from fastembed.common.model_description import ModelSource, PoolingType
from fastembed.rerank.cross_encoder import TextCrossEncoder

from . import config
from .corpus import Chunk

Mode = Literal["dense", "hybrid", "rerank"]

EMBEDDER = "bge-small-en-v1.5-int8"
RERANKER = "ms-marco-MiniLM-L-6-v2-int8"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

TextEmbedding.add_custom_model(
    model=EMBEDDER,
    pooling=PoolingType.CLS,
    normalization=True,
    sources=ModelSource(hf="Xenova/bge-small-en-v1.5"),
    dim=384,
    model_file="onnx/model_quantized.onnx",
)
TextCrossEncoder.add_custom_model(
    model=RERANKER,
    sources=ModelSource(hf="Xenova/ms-marco-MiniLM-L-6-v2"),
    model_file="onnx/model_quantized.onnx",
)


def tokenize(text: str) -> list[str]:
    return [t[:-1] if len(t) > 3 and t.endswith("s") else t for t in re.findall(r"[a-z0-9]+", text.lower())]


class BM25:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        docs = [Counter(tokenize(t)) for t in texts]
        lengths = np.array([sum(d.values()) for d in docs], dtype=float)
        self.norm = k1 * (1 - b + b * lengths / lengths.mean())
        self.k1 = k1
        self.n = len(docs)
        self.postings: dict[str, list[tuple[int, int]]] = {}
        for i, doc in enumerate(docs):
            for term, tf in doc.items():
                self.postings.setdefault(term, []).append((i, tf))

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(self.n)
        for term in set(tokenize(query)):
            hits = self.postings.get(term, [])
            idf = math.log(1 + (self.n - len(hits) + 0.5) / (len(hits) + 0.5))
            for i, tf in hits:
                out[i] += idf * tf * (self.k1 + 1) / (tf + self.norm[i])
        return out


class Search:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        texts = [c.indexed for c in chunks]
        models = str(config.CACHE / "models")
        self.embedder = TextEmbedding(EMBEDDER, cache_dir=models)
        self.reranker = TextCrossEncoder(RERANKER, cache_dir=models)
        self.bm25 = BM25(texts)
        key = hashlib.sha256("\0".join([EMBEDDER, *texts]).encode()).hexdigest()[:16]
        cached = config.CACHE / f"vectors-{key}.npy"
        if cached.exists():
            self.vectors = np.load(cached)
        else:
            self.vectors = np.array(list(self.embedder.embed(texts, batch_size=16)), dtype=np.float32)
            cached.parent.mkdir(parents=True, exist_ok=True)
            np.save(cached, self.vectors)

    def __call__(
        self, question: str, mode: Mode = "rerank", k: int = config.TOP_K
    ) -> list[tuple[Chunk, float]]:
        """The best chunks with the score of the last stage that ordered them."""
        query = next(iter(self.embedder.embed([QUERY_PREFIX + question])))
        dense = self.vectors @ np.asarray(query, dtype=np.float32)
        if mode == "dense":
            order = np.argsort(-dense)[:k]
            return [(self.chunks[i], float(dense[i])) for i in order]

        lexical = self.bm25.scores(question)
        fused = np.zeros(len(self.chunks))
        for scores in (dense, lexical):  # reciprocal rank fusion
            for rank, i in enumerate(np.argsort(-scores)[:50]):
                fused[i] += 1 / (60 + rank + 1)
        order = np.argsort(-fused)
        if mode == "hybrid":
            return [(self.chunks[i], float(fused[i])) for i in order[:k]]

        order = order[: config.CANDIDATES]
        scores = list(self.reranker.rerank(question, [self.chunks[i].indexed for i in order]))
        ranked = sorted(zip(order, scores, strict=True), key=lambda pair: -pair[1])[:k]
        return [(self.chunks[i], float(score)) for i, score in ranked]
