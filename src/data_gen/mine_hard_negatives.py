"""Sample high-ranking non-positive documents for binary relevance training."""

import random

from src.data_gen.check_leakage import check
from src.retrieval.hybrid_retriever import Hybrid
from src.utils.config import config, read, save


def mine(c) -> None:
    check(c)
    model = Hybrid(c)

    def candidates_by_query():
        pairs = read(c.pairs)
        for start in range(0, len(pairs), 128):
            batch = pairs[start : start + 128]
            hits = model.batch_search([r["query_roman_urdu"] for r in batch], 10)
            yield from zip(batch, hits)

    def examples():
        for r, hits in candidates_by_query():
            q = r["query_roman_urdu"]
            candidates = [
                h
                for h in hits
                if h.chunk_id != r["positive_chunk_id"] and h.text != r["positive_text"]
            ]
            if len(candidates) < 2:
                raise ValueError("Need at least two distinct negative passages")
            yield {
                "query_roman_urdu": q,
                "chunk_text": r["positive_text"],
                "label": 1,
                "is_hard_negative": False,
            }
            for h in random.sample(candidates, min(c.negatives, len(candidates))):
                yield {
                    "query_roman_urdu": q,
                    "chunk_text": h.text,
                    "label": 0,
                    "is_hard_negative": True,
                }

    save(c.labels, examples())


if __name__ == "__main__":
    mine(config())
