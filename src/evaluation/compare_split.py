"""Matched comparison with the earlier 160-query benchmark."""

import csv
import json
import numpy as np
from src.utils.config import ROOT, read
from src.evaluation.verify_benchmark import verify


def scores(rows):
    r = np.array([row["rank"] or np.inf for row in rows])
    return np.array([r == 1, r <= 3, r <= 5, 1 / r], dtype=float)


def compare():
    root = ROOT / "split_run"
    out = root / "results/run"
    verify(out, split=True)
    test = read(root / "eval.jsonl")
    assert test[:160] == read(ROOT / "expanded/eval.jsonl")
    audit = json.loads((root / "audit.json").read_text())
    names = ["base-A", "base-B", "base-C", "A", "B", "C", "A+C", "D", "E"]
    held = np.array(
        [
            r["ground_truth_chunk_id"].split(":")[0] in ("Migration", "Plagiarism")
            for r in test
        ]
    )
    table = []
    previous = {}
    current = {}
    for name in names:
        rows = read(out / (name + ".jsonl"))
        before = read(ROOT / "expanded/results/run" / (name + ".jsonl"))
        assert all(r["run"] == audit["sha256"] for r in rows)
        assert all(
            all(old[k] == v for k, v in t.items())
            for t, old in zip(test[:160], before, strict=True)
        )
        current[name] = scores(rows)
        previous[name] = scores(before)
    for scope, mask in [
        ("matched", np.arange(185) < 160),
        ("original", np.arange(185) < 120),
        ("new_seen", (np.arange(185) >= 120) & ~held),
        ("held_original", held & (np.arange(185) < 160)),
        ("held", held),
        ("all", np.ones(185, dtype=bool)),
    ]:
        keys = [
            r["clean_pair_id"] or r["query_id"] for i, r in enumerate(test) if mask[i]
        ]
        unique = np.unique(keys)
        n = len(unique)
        weights = np.random.default_rng(42).multinomial(
            n, np.ones(n) / n, size=10000
        ) @ (unique[:, None] == np.array(keys))
        weights = weights / weights.sum(axis=1, keepdims=True)
        for name in names:
            for ref, base in [
                ("previous_same_pipeline", previous[name]),
                ("current_C", current["C"]),
            ]:
                if ref.startswith("previous") and mask[160:].any():
                    continue
                a = current[name][:, mask]
                b = base[:, mask[: base.shape[1]]]
                for metric, x, y in zip(
                    ["Recall@1", "Recall@3", "Recall@5", "MRR"], a, b, strict=True
                ):
                    low, high = np.percentile(weights @ (x - y), [2.5, 97.5])
                    table.append(
                        [
                            name,
                            scope,
                            len(keys),
                            n,
                            metric,
                            ref,
                            y.mean(),
                            x.mean(),
                            (x - y).mean(),
                            low,
                            high,
                        ]
                    )
    with (out / "comparison.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "pipeline",
                "scope",
                "n",
                "intents",
                "metric",
                "reference",
                "before",
                "after",
                "delta",
                "ci_low",
                "ci_high",
            ]
        )
        w.writerows(table)
    print("Verified matched comparisons", len(table))


if __name__ == "__main__":
    compare()
