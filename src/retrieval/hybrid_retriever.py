"""Reciprocal rank fusion with equal channel weights."""

import pickle
from collections import Counter

import numpy as np

from src.ingestion.build_indexes import words
from src.retrieval.base_retriever import Hit, Retriever
from src.retrieval.dense_retriever import Dense


class Hybrid(Retriever):
    def __init__(self, c, tuned: bool = False):
        self.dense = Dense(c, tuned)
        self.text = {r["chunk_id"]: r["text"] for r in self.dense.rows}
        with (c.proc / "bm25.pkl").open("rb") as f:
            self.bm = pickle.load(f)

    def search(self, query: str, k: int) -> list[Hit]:
        return self.batch_search([query], k)[0]

    def batch_search(self, queries: list[str], k: int) -> list[list[Hit]]:
        """Encode a batch once, then fuse each lexical and dense ranking."""
        depth = max(k, 50)
        vectors = self.dense.encoder.encode(queries, False)
        _, indices = self.dense.index.search(vectors, depth)
        return [
            self.fuse(query, [self.dense.rows[i]["chunk_id"] for i in ids if i >= 0], k)
            for query, ids in zip(queries, indices)
        ]

    def fuse(self, query: str, dense: list[str], k: int) -> list[Hit]:
        depth = max(k, 50)
        scores = self.bm.get_scores(words(query))
        lexical = [
            self.dense.rows[i]["chunk_id"]
            for i in np.argsort(-scores)[:depth]
            if scores[i] > 0
        ]
        fused = Counter()
        for ranking in (dense, lexical):
            for rank, key in enumerate(ranking, 1):
                fused[key] += 1 / (60 + rank)
        return [Hit(key, score, self.text[key]) for key, score in fused.most_common(k)]
