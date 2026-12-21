"""Judge evidence support independently of reference-answer correctness."""

from src.utils.llm_client import ask


def judge(c, evidence: str, answer: str) -> float:
    score = float(
        ask(
            c,
            "Return only a number between 0 and 1: the fraction of factual claims "
            "in the bilingual answer supported by the provided evidence. Score unsupported "
            "claims zero. A justified abstention scores one.",
            f"Evidence:\n{evidence}\nAnswer:\n{answer}",
            "1",
        )
    )
    if not 0 <= score <= 1:
        raise ValueError("Invalid judge output")
    return score
