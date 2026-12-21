"""Audit the frozen evaluation questions against both training files."""

import hashlib
import json
from collections import Counter

from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

from src.data_gen.check_leakage import gold, normalize
from src.utils.config import ROOT, config


def run(c):
    c.gold = ROOT / "data/gold_test/gold_test.jsonl"
    test = gold(c)
    assert Counter(r["query_type"] for r in test) == {"clean": 90, "noisy": 30}
    assert len({r["clean_pair_id"] for r in test if r["query_type"] == "noisy"}) == 30
    qs = [normalize(r["query_roman_urdu"]) for r in test]
    assert len(set(qs)) == 120
    train = set()
    counts = Counter()
    roman = set()
    for path in [c.pairs, c.labels]:
        with path.open(encoding="utf8") as f:
            for line in f:
                r = json.loads(line)
                counts[path.name] += 1
                q = normalize(r["query_roman_urdu"])
                if path == c.pairs:
                    roman.add(q)
                    train.add(normalize(r["english_query"]))
                else:
                    assert q in roman
                train.add(q)
    assert counts[c.pairs.name] == 52200 and counts[c.labels.name] == 208800
    items = sorted(train)
    tokens = [set(s.split()) for s in items]
    matches = []
    for r, q in zip(test, qs):
        a = set(q.split())
        l = process.extractOne(q, items, scorer=Levenshtein.normalized_similarity)
        j, i = max((len(a & t) / len(a | t), i) for i, t in enumerate(tokens))
        matches.append(
            dict(
                id=r["query_id"],
                exact=q in train,
                lev=l[1],
                jaccard=j,
                nearest_lev=l[0],
                nearest_jaccard=items[i],
            )
        )
    failures = [r for r in matches if max(r["lev"], r["jaccard"]) >= c.similarity]
    report = dict(
        sha256=hashlib.sha256(c.gold.read_bytes()).hexdigest(),
        counts=counts,
        threshold=c.similarity,
        exact=sum(r["exact"] for r in matches),
        flagged=len(failures),
        matches=matches,
    )
    out = ROOT / "results/benchmark120"
    out.mkdir(exist_ok=True, parents=True)
    (out / "leakage.json").write_text(json.dumps(report, indent=2))
    print(failures, max(r["lev"] for r in matches), max(r["jaccard"] for r in matches))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    run(config())
