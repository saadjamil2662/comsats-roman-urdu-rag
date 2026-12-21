"""D uses the adapted query tower. E learns query-dependent rank weights."""

import json
from collections import Counter

import numpy as np

from src.retrieval.base_retriever import Hit, Retriever
from src.retrieval.dense_retriever import Dense
from src.retrieval.rerank_retriever import Rerank
from src.utils.config import read


class NoiseDense(Dense):
    def __init__(self, c):
        from sentence_transformers import SentenceTransformer

        super().__init__(c, True)
        self.encoder.model = SentenceTransformer(str(c.proc.parent / "noise_encoder"))
        self.encoder.model.max_seq_length = 96


class Adaptive(Retriever):
    def __init__(self, c, fit=False):
        self.models = [NoiseDense(c), Dense(c, True), Dense(c), Rerank(c)]
        self.path = c.proc.parent / "E.json"
        if not fit:
            self.params = json.loads(self.path.read_text())

    def rankings(self, q):
        results = [m.search(q, 15) for m in self.models]
        features = []
        for hits in results:
            top = hits[0].score
            features.extend(
                [
                    top,
                    top - hits[1].score,
                    top - hits[4].score,
                    sum(hits[0].chunk_id == other[0].chunk_id for other in results),
                ]
            )
        features.extend(
            [len(q), sum(ch in "aeiou" for ch in q.lower()) / max(1, len(q))]
        )
        return results, features

    def fit(self, c):
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler

        x, y = [], []
        for i, row in enumerate(read(c.proc.parent / "calibration.jsonl")):
            for field in ("q", "noisy"):
                results, features = self.rankings(row[field])
                x.append(features)
                y.append([int(h[0].chunk_id == row["key"]) for h in results])
            if i % 100 == 0:
                print("E calibration", i, flush=True)
        scaler = StandardScaler().fit(x)
        xx = scaler.transform(x)
        params = []
        for label in np.array(y).T:
            lr = LogisticRegression(C=0.2, max_iter=1000).fit(xx, label)
            params.append([lr.coef_[0].tolist(), float(lr.intercept_[0])])
        self.params = dict(
            n=len(x),
            mean=scaler.mean_.tolist(),
            scale=scaler.scale_.tolist(),
            heads=params,
        )
        self.path.write_text(json.dumps(self.params))

    def search(self, query: str, k: int) -> list[Hit]:
        results, features = self.rankings(query)
        z = (np.array(features) - self.params["mean"]) / self.params["scale"]
        scores = Counter()
        texts = {}
        for hits, (weights, bias) in zip(results, self.params["heads"]):
            p = 1 / (1 + np.exp(-np.clip(z @ weights + bias, -15, 15)))
            for rank, h in enumerate(hits, 1):
                scores[h.chunk_id] += p**2 / (10 + rank)
                texts[h.chunk_id] = h.text
        return [
            Hit(key, float(score), texts[key]) for key, score in scores.most_common(k)
        ]
