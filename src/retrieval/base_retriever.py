"""Shared retrieval contract with synchronized timings."""

import time
from abc import ABC, abstractmethod
from typing import NamedTuple

import torch


class Hit(NamedTuple):
    chunk_id: str
    score: float
    text: str


def sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class Retriever(ABC):
    @abstractmethod
    def search(self, query: str, k: int) -> list[Hit]:
        """Return scored passages."""

    def retrieve(self, query: str, k: int) -> tuple[list[Hit], float]:
        sync()
        start = time.perf_counter() * 1000
        hits = self.search(query, k)
        sync()
        return hits, time.perf_counter() * 1000 - start
