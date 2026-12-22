"""Validate exports, then bootstrap model differences by independent question."""

import csv
from pathlib import Path

import numpy as np

from src.utils.config import ROOT, read


def verify(path: Path, expanded=False, split=False):
    expanded = expanded or split
    gold = read(
        ROOT
        / (
            "split_run/eval.jsonl"
            if split
            else "expanded/eval.jsonl"
            if expanded
            else "data/gold_test/gold_test.jsonl"
        )
    )
    docs = {
        row["chunk_id"]
        for row in read(
            ROOT / ("expanded" if expanded else "data") / "processed/chunks.jsonl"
        )
    }
    with (path / "results.csv").open(encoding="utf8") as f:
        stats = list(csv.DictReader(f))
    names = ["C", "D", "E"]
    assert len(stats) == len(names) * 3
    clusters = [r["query_id"] for r in gold if r["query_type"] == "clean"]
    membership = np.array(
        [
            [int((r["clean_pair_id"] or r["query_id"]) == key) for r in gold]
            for key in clusters
        ]
    )
    assert membership.shape == (
        (139, 185) if split else (120, 160) if expanded else (90, 120)
    ) and np.all(membership.sum(axis=0) == 1)
    rng = np.random.default_rng(42)
    n = len(clusters)
    weights = rng.multinomial(n, np.ones(n) / n, size=10000) @ membership

    with (path / "manual_review.csv").open(encoding="utf8") as f:
        reviews = list(csv.DictReader(f))
    assert len(reviews) == len(names) * len(gold)
    if split:
        import re

        def shingles(row):
            words = re.findall(r"\w+", row["text"].casefold())
            return set(zip(*(words[i:] for i in range(10))))

        train = set().union(
            *(shingles(r) for r in read(ROOT / "split_run/train_chunks.jsonl"))
        )
        excluded = {
            r["chunk_id"]
            for r in read(ROOT / "split_run/held_chunks.jsonl")
            if train & shingles(r)
        }
        print("Shared 10-word sequences in", sorted(excluded))
    cohorts = []
    vs_c = []
    for name in names:
        rows = read(path / (name + ".jsonl"))
        assert len(rows) == len(gold)
        for row, r in zip(rows, gold, strict=True):
            assert all(row[k] == v for k, v in r.items()) and row["pipeline"] == name
            assert row["mock"] is False and row["answer"].strip() and row["evidence"]
            assert 0 <= row["faithfulness"] <= 1 and row["latency_ms"] > 0
            ids = row["retrieved_ids"]
            assert len(set(ids)) == len(ids) == 15 and set(ids) <= docs
            target = r["ground_truth_chunk_id"]
            assert row["rank"] == (ids.index(target) + 1 if target in ids else 0)
        ranks = np.array([row["rank"] or np.inf for row in rows])
        values = np.array([ranks <= 1, ranks <= 3, ranks <= 5, 1 / ranks])
        metrics = ["Recall@1", "Recall@3", "Recall@5", "MRR"]
        for subset in ("overall", "clean", "noisy"):
            keep = [subset == "overall" or row["query_type"] == subset for row in rows]
            ref = next(
                s for s in stats if s["pipeline"] == name and s["subset"] == subset
            )
            assert np.allclose(
                values[:, keep].mean(axis=1), [float(ref[k]) for k in metrics]
            )
            times = [row["latency_ms"] for row, ok in zip(rows, keep) if ok]
            assert np.allclose(
                [np.mean(times), np.percentile(times, 95)],
                [float(ref["mean_ms"]), float(ref["p95_ms"])],
            )
            assert np.isclose(
                np.mean([row["faithfulness"] for row, ok in zip(rows, keep) if ok]),
                float(ref["faithfulness"]),
            )
        if expanded:
            if name == "C":
                tuned = values
            groups = {
                "all": slice(None),
                "original": slice(120),
                "transfer": slice(120, None),
            }
            if split:
                mask = np.array(
                    [
                        r["ground_truth_chunk_id"].split(":")[0]
                        in ("Migration", "Plagiarism")
                        for r in rows
                    ]
                )
                groups = {
                    "all": slice(None),
                    "matched": slice(160),
                    "original": slice(120),
                    "seen": ~mask,
                    "new_seen": (~mask) & (np.arange(185) >= 120),
                    "held": mask,
                    "held_strict": mask
                    & np.array(
                        [r["ground_truth_chunk_id"] not in excluded for r in rows]
                    ),
                    "held_original": mask & (np.arange(185) < 160),
                    "held_fresh": slice(160, None),
                    **{
                        doc: np.array(
                            [
                                r["ground_truth_chunk_id"].startswith(doc + ":")
                                for r in rows
                            ]
                        )
                        for doc in ("Migration", "Plagiarism")
                    },
                }
            for scope, sl in groups.items():
                selected = np.array(rows, dtype=object)[sl]
                for subset in ("overall", "clean", "noisy"):
                    keep = np.array(
                        [
                            subset == "overall" or r["query_type"] == subset
                            for r in selected
                        ]
                    )
                    cohorts.append(
                        [
                            name,
                            scope,
                            subset,
                            int(keep.sum()),
                            *values[:, sl][:, keep].mean(axis=1),
                        ]
                    )
                    if name in ("D", "E") and subset == "overall":
                        w = weights[:, sl].astype(float)
                        for metric, d in zip(metrics, values[:, sl] - tuned[:, sl]):
                            w_ok = w[w.sum(axis=1) > 0]
                            bounds = np.percentile(
                                (w_ok @ d) / w_ok.sum(axis=1), [2.5, 97.5]
                            )
                            vs_c.append([name, scope, metric, d.mean(), *bounds])
    if expanded:
        for file, fields, content in [
            ("cohorts", ["pipeline", "scope", "subset", "n", *metrics], cohorts),
            (
                "vs_reranker",
                ["pipeline", "scope", "metric", "delta_vs_C", "lo", "hi"],
                vs_c,
            ),
        ]:
            with (path / (file + ".csv")).open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(fields)
                writer.writerows(content)
    print("Verified", len(reviews), "rows and", len(stats), "summary rows.")


if __name__ == "__main__":
    verify(ROOT / "split_run/results/run", split=True)
