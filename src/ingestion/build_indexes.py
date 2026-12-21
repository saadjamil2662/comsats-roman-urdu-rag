"""Build aligned cosine and lexical indexes."""

import hashlib
import pickle
import re

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from src.utils.config import config, read


def words(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold())


def signature(c) -> str:
    return hashlib.sha256(
        c.chunks.read_bytes() + str((c.encoder, c.prefixes)).encode()
    ).hexdigest()


class Encoder:
    def __init__(self, c, tuned: bool = False):
        self.prefix = c.prefixes[c.encoder]
        self.mock = c.smoke_test and not tuned
        if not self.mock:
            from sentence_transformers import SentenceTransformer

            self.model = SentenceTransformer(
                str(c.models / "embedder_finetuned") if tuned else c.encoder_path
            )
            self.model.max_seq_length = 512

    def encode(self, texts: list[str], passage: bool) -> np.ndarray:
        inputs = [self.prefix[int(passage)] + t for t in texts]
        if not self.mock:
            return self.model.encode(
                inputs, normalize_embeddings=True, batch_size=8
            ).astype("float32")
        vectors = np.zeros((len(inputs), 512), dtype="float32")
        for row, text in zip(vectors, inputs):
            for word in words(text):
                row[int(hashlib.sha256(word.encode()).hexdigest(), 16) % len(row)] += 1
        faiss.normalize_L2(vectors)
        return vectors


def build(c, tuned: bool = False) -> None:
    rows = read(c.chunks)
    texts = [r["text"] for r in rows]
    vectors = Encoder(c, tuned).encode(texts, True)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    dest = c.proc / ("faiss_finetuned.index" if tuned else "faiss.index")
    faiss.write_index(index, str(dest))
    if not tuned:
        with (c.proc / "bm25.pkl").open("wb") as f:
            pickle.dump(BM25Okapi([words(t) for t in texts]), f)
    dest.with_suffix(".sha256").write_text(signature(c))


if __name__ == "__main__":
    build(config())
