"""Bilingual evidence-grounded answers."""

from src.retrieval.base_retriever import Hit
from src.utils.llm_client import ask


def context(hits: list[Hit]) -> str:
    return "\n".join(f"[{h.chunk_id}] {h.text}" for h in hits)


def answer(c, query: str, hits: list[Hit]) -> str:
    return ask(
        c,
        "Answer in both Pakistani Roman Urdu and English for COMSATS Islamabad campus. "
        "Identify dated policies by year. Never infer campus availability from general eligibility. "
        "Use only the evidence, cite chunk IDs "
        "for each claim, and state when information is missing.",
        query + "\n" + context(hits),
        "Mock evidence only: " + context(hits[:1]),
    )
