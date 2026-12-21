"""Fail closed on missing gold or exact and fuzzy overlaps."""

import re

from rapidfuzz.distance import Levenshtein

from src.utils.config import config, read


def normalize(s: str) -> str:
    return " ".join(re.findall(r"\w+", s.casefold()))


def similar(a: str, b: str, threshold: float) -> bool:
    a, b = normalize(a), normalize(b)
    x, y = set(a.split()), set(b.split())
    return (
        a == b
        or Levenshtein.normalized_similarity(a, b) >= threshold
        or len(x & y) >= threshold * len(x | y)
    )


def gold(c) -> list[dict]:
    rows = read(c.gold)
    ids = {r["query_id"]: r for r in rows}
    chunks = {r["chunk_id"] for r in read(c.chunks)}
    if len(ids) != len(rows) or not rows:
        raise ValueError("Supply unique human gold queries before proceeding")
    for r in rows:
        if (
            not r["query_roman_urdu"].strip()
            or not r["reference_answer"].strip()
            or r["ground_truth_chunk_id"] not in chunks
            or r["query_type"] not in ("clean", "noisy")
        ):
            raise ValueError(r)
        if r["query_type"] == "noisy":
            pair = ids.get(r["clean_pair_id"])
            if (
                not pair
                or pair["query_type"] != "clean"
                or pair["ground_truth_chunk_id"] != r["ground_truth_chunk_id"]
            ):
                raise ValueError(f"Invalid clean pair {r}")
    return rows


def overlaps(row: dict, test: list[dict], threshold: float) -> bool:
    return any(
        similar(row[field], g["query_roman_urdu"], threshold)
        for field in ("query_roman_urdu", "english_query")
        if field in row
        for g in test
    )


def check(c, labels: bool = False) -> None:
    test = gold(c)
    from rapidfuzz import process

    blocked = [normalize(g["query_roman_urdu"]) for g in test]
    sets = [set(s.split()) for s in blocked]
    checked = set()

    def flagged(s):
        if s in checked:
            return False
        checked.add(s)
        words = set(s.split())
        return process.extractOne(
            s,
            blocked,
            scorer=Levenshtein.normalized_similarity,
            score_cutoff=c.similarity,
        ) is not None or any(
            len(words & t) >= c.similarity * len(words | t) for t in sets
        )

    for path in [c.pairs, c.labels] if labels else [c.pairs]:
        for row in read(path):
            if any(
                flagged(normalize(row[k]))
                for k in ("query_roman_urdu", "english_query")
                if k in row
            ):
                raise ValueError(f"Gold overlap in {path}: {row['query_roman_urdu']}")


if __name__ == "__main__":
    c = config()
    check(c, c.labels.exists())
    print("No query overlap detected.")
