"""Cross-encoder reranking of hybrid candidates."""

import torch

from src.retrieval.base_retriever import Hit, Retriever
from src.retrieval.hybrid_retriever import Hybrid


class Rerank(Retriever):
    def __init__(self, c, tuned: bool = False):
        self.hybrid = Hybrid(c, tuned)
        self.c = c
        if not c.smoke_test or (c.models / "reranker_finetuned").exists():
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            path = c.models / "reranker_finetuned"
            self.tok = AutoTokenizer.from_pretrained(path)
            self.model = AutoModelForSequenceClassification.from_pretrained(path).eval()
            if torch.cuda.is_available():
                self.model.cuda().half()

    @torch.inference_mode()
    def search(self, query: str, k: int) -> list[Hit]:
        hits = self.hybrid.search(query, self.c.top_k)
        if not hasattr(self, "model"):
            return hits[:k]
        output = []
        for i in range(0, len(hits), 8):
            batch = hits[i : i + 8]
            x = self.tok(
                [query] * len(batch),
                [h.text for h in batch],
                padding=True,
                truncation=True,
                max_length=self.c.max_length,
                return_tensors="pt",
            )
            scores = self.model(**x.to(self.model.device)).logits.flatten().tolist()
            output.extend(h._replace(score=s) for h, s in zip(batch, scores))
        return sorted(output, key=lambda h: -h.score)[:k]
