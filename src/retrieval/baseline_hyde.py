"""LLM-assisted cross-lingual retrieval."""

from src.retrieval.base_retriever import Hit, Retriever
from src.retrieval.dense_retriever import Dense
from src.utils.llm_client import ask


class HyDE(Retriever):
    def __init__(self, c):
        self.c = c
        self.dense = Dense(c)

    def search(self, query: str, k: int) -> list[Hit]:
        transformed = ask(
            self.c,
            "Write only a short hypothetical English university handbook paragraph answering this Roman Urdu question.",
            query,
            query,
        )
        return self.dense.search(transformed, k)
