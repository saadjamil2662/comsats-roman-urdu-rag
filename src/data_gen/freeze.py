"""Freeze disjoint documents and identify low-information passages before training."""

import hashlib
import json

from src.utils.config import ROOT, read, save

hold = ("Migration.pdf", "Plagiarism.pdf")


def freeze():
    out = ROOT / "split_run"
    out.mkdir(exist_ok=True)
    rows = read(ROOT / "expanded/processed/chunks.jsonl")
    seen = [r for r in rows if r["source_pdf"] not in hold]
    unseen = [r for r in rows if r["source_pdf"] in hold]
    assert len(seen) == 242 and len(unseen) == 50
    assert not {r["text"] for r in seen} & {r["text"] for r in unseen}
    save(out / "train_chunks.jsonl", seen)
    save(out / "held_chunks.jsonl", unseen)
    (out / "split.json").write_text(
        json.dumps(
            {
                "held": hold,
                "train": sorted({r["source_pdf"] for r in seen}),
                "corpus_sha256": hashlib.sha256(
                    (ROOT / "expanded/processed/chunks.jsonl").read_bytes()
                ).hexdigest(),
                "train_chunks": len(seen),
                "held_chunks": len(unseen),
            },
            indent=2,
        )
    )

    test = read(ROOT / "expanded/eval.jsonl")
    for i, line in enumerate((out / "new_questions.txt").read_text().splitlines(), 1):
        key, q, a, *variant = line.split("|")
        assert key in {r["chunk_id"] for r in unseen}
        for j, s in enumerate([q] + variant):
            test.append(
                {
                    "query_id": f"H{i:02}" + ("N" if j else ""),
                    "query_roman_urdu": s,
                    "query_type": "noisy" if j else "clean",
                    "clean_pair_id": f"H{i:02}" if j else None,
                    "ground_truth_chunk_id": key,
                    "reference_answer": a,
                }
            )
    assert len(test) == len({r["query_id"] for r in test}) == 185
    assert len({r["query_roman_urdu"] for r in test}) == 185
    save(out / "eval.jsonl", test)


if __name__ == "__main__":
    freeze()
