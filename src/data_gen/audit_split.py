"""Confirm document separation and check every question used to fit A through E."""

import hashlib
import json
import random
from collections import Counter

from src.data_gen.check_leakage import gold, normalize
from src.data_gen.split_pool import screen
from src.utils.config import ROOT, config, read


def audit(c, root):
    c.gold = root / "eval.jsonl"
    test = gold(c)
    corpus = read(c.chunks)
    train = read(root / "train_chunks.jsonl")
    held = read(root / "held_chunks.jsonl")
    assert len(train) == 242 and len(held) == 50 and len(corpus) == 292
    docs = {r["chunk_id"]: r["text"] for r in train}
    reserved = {r["chunk_id"] for r in held}
    assert not reserved.intersection(docs)
    assert not {r["source_pdf"] for r in train} & {r["source_pdf"] for r in held}
    assert {r["chunk_id"]: r for r in corpus} == {
        r["chunk_id"]: r for r in train + held
    }
    assert (
        len(test) == 185
        and sum(r["ground_truth_chunk_id"] in reserved for r in test) == 40
    )
    flagged = screen([r["query_roman_urdu"] for r in test])
    questions = {}
    seen = set()
    normalized = {k: normalize(v) for k, v in docs.items()}
    for r in read(c.pairs):
        key = r["positive_chunk_id"]
        q = r["query_roman_urdu"]
        assert r["positive_text"] == docs[key]
        assert normalize(r["evidence_span"]) in normalized[key]
        assert (
            normalize(q) not in seen
            and not flagged(normalize(q))
            and not flagged(normalize(r["english_query"]))
        )
        questions[q] = key
        seen.add(normalize(q))
    assert len(questions) == 52200
    print("Verified all pairs", flush=True)
    allowed = set(docs.values())
    labels = Counter()
    with c.labels.open(encoding="utf8") as f:
        for line in f:
            r = json.loads(line)
            q = r["query_roman_urdu"]
            assert r["chunk_text"] in allowed and r["label"] == int(
                r["chunk_text"] == docs[questions[q]]
            )
            labels[q, r["label"]] += 1
    assert all(labels[q, 1] == 1 and labels[q, 0] == 3 for q in questions)
    qs = sorted(questions)
    random.Random(c.seed).shuffle(qs)
    counts = {}
    for file, group in [
        ("augmented", qs[5220:]),
        ("calibration", qs[:600]),
        ("noise_valid", qs[600:1000]),
    ]:
        rows = read(c.data / (file + ".jsonl"))
        counts[file] = len(rows)
        group = set(group)
        for r in rows:
            assert r["q"] in group and r["key"] == questions[r["q"]]
            s = normalize(r["noisy"])
            assert s not in seen and not flagged(s)
            seen.add(s)
    assert json.loads((c.data / "E.json").read_text())["n"] == 2 * counts["calibration"]
    raw = c.gold.read_bytes()
    corpus_bytes = c.chunks.read_bytes()
    token = hashlib.sha256(
        (root / "train_chunks.jsonl").read_bytes() + corpus_bytes + raw
    ).hexdigest()
    assert token == json.loads((root / "selection.json").read_text())["token"]
    result = dict(
        token=token,
        sha256=hashlib.sha256(raw).hexdigest(),
        chunks_sha256=hashlib.sha256(corpus_bytes).hexdigest(),
        flagged=0,
        labels=sum(labels.values()),
        pairs=len(questions),
        fit=46980,
        validation=4620,
        passages=len(set(questions.values())),
        **counts,
    )
    print(result)
    (root / "audit.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    audit(config(), ROOT / "split_run")
