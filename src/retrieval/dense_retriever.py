"""E5 query encoding and aligned FAISS lookup."""

import faiss

from src.ingestion.build_indexes import Encoder, signature
from src.retrieval.base_retriever import Hit, Retriever
from src.utils.config import read


class Dense(Retriever):
    def __init__(self, c, tuned: bool = False):
        path = c.proc / ("faiss_finetuned.index" if tuned else "faiss.index")
        if path.with_suffix(".sha256").read_text() != signature(c):
            raise ValueError("Rebuild stale index")
        self.rows = read(c.chunks)
        self.index = faiss.read_index(str(path))
        self.encoder = Encoder(c, tuned)

    def search(self, query: str, k: int) -> list[Hit]:
        scores, ids = self.index.search(self.encoder.encode([query], False), k)
        return [
            Hit(self.rows[i]["chunk_id"], float(s), self.rows[i]["text"])
            for s, i in zip(scores[0], ids[0])
            if i >= 0
        ]
