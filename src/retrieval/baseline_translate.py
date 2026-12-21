"""LLM-assisted cross-lingual retrieval."""

from src.retrieval.base_retriever import Hit, Retriever
from src.retrieval.dense_retriever import Dense
from src.utils.llm_client import ask


class Translate(Retriever):
    def __init__(self, c):
        self.c = c
        self.dense = Dense(c)

    def search(self, query: str, k: int) -> list[Hit]:
        transformed = ask(
            self.c,
            "Translate this Roman Urdu question to an English search query. Return only the query.",
            query,
            query,
        )
        return self.dense.search(transformed, k)
