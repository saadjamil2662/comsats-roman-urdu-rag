"""Generate in small resumable batches, filtering before persistence."""

import json
from collections import Counter

from src.data_gen.check_leakage import gold, normalize, overlaps
from src.utils.config import append, config, read
from src.utils.llm_client import ask

TASK = """Write natural Pakistani student questions for COMSATS Islamabad campus grounded in this English excerpt.
Use only Islamabad or shared rules. Never infer campus availability from general eligibility.
Code-switch (e.g. CGPA drop hone par probation kab lagti hai?). For noisy items use casual
WhatsApp spelling, dropped vowels and variants like admision, waqat, ktni or scolarship.
Return only a JSON array of objects with query_roman_urdu and english_query (a clean
English search query with identical meaning). Vary syntax and intent. Avoid repetition."""


def generate(c) -> None:
    if c.mock and not c.smoke_test:
        raise ValueError("Use --smoke-test to isolate mock training data")
    test = gold(c)
    chunks = {r["chunk_id"]: r["text"] for r in read(c.chunks)}
    counts, seen = Counter(), set()
    history = {key: [] for key in chunks}
    for r in read(c.pairs) if c.pairs.exists() else []:
        key = r["positive_chunk_id"]
        if chunks.get(key) != r["positive_text"] or overlaps(r, test, c.similarity):
            raise ValueError("Existing pairs stale or leaked")
        counts[key] += 1
        history[key] = (history[key] + [r["query_roman_urdu"]])[-10:]
        seen.add(normalize(r["query_roman_urdu"]))
    target = 2 if c.smoke_test else c.pairs_per_chunk
    print("Target pairs:", target * len(chunks), flush=True)
    for key, text in chunks.items():
        recent = history[key]
        stalls = 0
        while counts[key] < target:
            start = counts[key]
            n = min(c.generation_batch, target - start)
            noisy = round((start + n) * c.noise) - round(start * c.noise)
            mock = [
                {
                    "query_roman_urdu": f"{text.split()[0]} ka rule btao {i}",
                    "english_query": f"What is the {text.split()[0]} rule?",
                }
                for i in range(start, start + n)
            ]
            request = f"Make {n} questions, first {noisy} noisy, remainder clean. Batch {start}.\n{text}"
            if start:
                request += (
                    "\nAvoid variants identical to these recent examples: "
                    + json.dumps(recent)
                )
            raw = ask(c, TASK, request, json.dumps(mock), 0.95)
            try:
                items = json.loads(raw.removeprefix("```json").removesuffix("```"))
            except json.JSONDecodeError:
                items = []
            for item in items[:n] if isinstance(items, list) else []:
                if not isinstance(item, dict) or not all(
                    isinstance(item.get(f), str) and normalize(item[f])
                    for f in ("query_roman_urdu", "english_query")
                ):
                    continue
                q = normalize(item["query_roman_urdu"])
                if q in seen or overlaps(item, test, c.similarity):
                    continue
                append(
                    c.pairs,
                    {
                        "query_roman_urdu": item["query_roman_urdu"],
                        "english_query": item["english_query"],
                        "positive_chunk_id": key,
                        "positive_text": text,
                    },
                )
                seen.add(q)
                recent.append(q)
                recent = recent[-10:]
                counts[key] += 1
            stalls = stalls + 1 if start == counts[key] else 0
            if stalls >= 3:
                raise RuntimeError(
                    f"No new valid examples for {key}. Review excerpt and model before resuming."
                )


if __name__ == "__main__":
    generate(config())
