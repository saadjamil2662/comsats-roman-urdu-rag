"""Validate the expanded labels and every training or calibration query."""

import hashlib
import json

from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

from src.data_gen.check_leakage import normalize
from src.utils.config import ROOT, read, save

root = ROOT / "expanded"


def main():
    test = read(ROOT / "data/gold_test/gold_test.jsonl") + read(root / "transfer.jsonl")
    ids = {r["query_id"]: r for r in test}
    corpus = read(root / "processed/chunks.jsonl")
    docs = {r["chunk_id"] for r in corpus}
    assert len(docs) == len(corpus) == 292 and len(test) == len(ids) == 160
    assert len({normalize(r["query_roman_urdu"]) for r in test}) == 160
    assert sum(r["query_type"] == "noisy" for r in test) == 40
    for r in test:
        assert r["ground_truth_chunk_id"] in docs
        if r["query_type"] == "noisy":
            pair = ids[r["clean_pair_id"]]
            assert (
                pair["query_type"] == "clean"
                and pair["ground_truth_chunk_id"] == r["ground_truth_chunk_id"]
            )
    raw = ROOT / "provisional/full/data/synthetic_train"
    inputs = read(raw / "synthetic_pairs.jsonl")
    train = {
        normalize(r[k]) for r in inputs for k in ("query_roman_urdu", "english_query")
    }
    aug = read(root / "processed/augmented.jsonl")
    cal = read(root / "processed/calibration.jsonl")
    assert not {r[k] for r in aug for k in ("q", "noisy")} & {
        r[k] for r in cal for k in ("q", "noisy")
    }
    train.update(normalize(r[k]) for r in aug + cal for k in ("q", "noisy"))
    pool = sorted(train)
    bags = [set(s.split()) for s in pool]
    matches = []
    for row in test:
        q = normalize(row["query_roman_urdu"])
        a = set(q.split())
        best = process.extractOne(q, pool, scorer=Levenshtein.normalized_similarity)
        j = max(len(a & b) / len(a | b) for b in bags)
        matches.append(
            dict(id=row["query_id"], lev=best[1], jaccard=j, nearest=best[0])
        )
    assert max(max(r["lev"], r["jaccard"]) for r in matches) < 0.9
    save(root / "eval.jsonl", test)
    report = dict(
        sha256=hashlib.sha256((root / "eval.jsonl").read_bytes()).hexdigest(),
        chunks_sha256=hashlib.sha256(
            (root / "processed/chunks.jsonl").read_bytes()
        ).hexdigest(),
        flagged=0,
        augmented=len(aug),
        calibration=len(cal),
        unique_strings=len(pool),
        matches=matches,
    )
    (root / "audit.json").write_text(json.dumps(report, indent=2))
    print(
        len(test),
        len(pool),
        max(m["lev"] for m in matches),
        max(m["jaccard"] for m in matches),
    )


if __name__ == "__main__":
    main()
