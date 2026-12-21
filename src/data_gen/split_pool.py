"""Curate the split-v2 dataset and run the same checks locally and remotely."""

import random
from collections import Counter

from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

from src.data_gen.check_leakage import normalize
from src.utils.config import read, save


def screen(questions):
    blocked = [normalize(q) for q in questions]
    sets = [set(s.split()) for s in blocked]

    def flagged(s):
        words = set(s.split())
        return process.extractOne(
            s, blocked, scorer=Levenshtein.normalized_similarity, score_cutoff=0.9
        ) is not None or any(len(words & t) >= 0.9 * len(words | t) for t in sets)

    return flagged


def curate(c, questions, fresh, prior):
    rng = random.Random(c.seed)
    docs = {r["chunk_id"]: r["text"] for r in read(c.chunks)}
    assert len(docs) == 242
    texts = {key: normalize(s) for key, s in docs.items()}
    rejected = Counter()
    en = Counter()
    counts = Counter()
    keys = Counter()
    taken = set()
    output = []
    flagged = screen(questions)
    for name, path in [("new", fresh), ("admissions", prior)]:
        pool = read(path)
        rng.shuffle(pool)
        for r in pool:
            key = r["positive_chunk_id"]
            assert key in docs and key.startswith("Undergraduate-Guide") == (
                name == "admissions"
            )
            q = normalize(r["query_roman_urdu"])
            e = normalize(r["english_query"])
            span = normalize(r["evidence_span"])
            if not span or span not in texts[key]:
                rejected["span"] += 1
            elif name == "new" and not (
                r["english_query"].endswith("?") or r["query_roman_urdu"].endswith("?")
            ):
                rejected["not_question"] += 1
            elif q in taken or en[e] >= 5:
                rejected["repetition"] += 1
            elif flagged(q) or flagged(e):
                rejected["test_similarity"] += 1
            else:
                output.append(dict(r, positive_text=docs[key]))
                taken.add(q)
                en[e] += 1
                counts[name] += 1
                keys[key] += 1
                if len(output) == 52200:
                    break
    print("Accepted", counts, "rejected", rejected, "passages", len(keys), flush=True)
    assert len(output) == 52200
    rng.shuffle(output)
    save(c.pairs, output)
    return {
        "accepted": counts,
        "rejected": rejected,
        "by_passage": keys,
        "missing": sorted(set(docs) - set(keys)),
    }
