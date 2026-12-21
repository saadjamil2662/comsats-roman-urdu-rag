"""Measure spelling sensitivity on matched questions only."""

import csv
from collections import defaultdict
from statistics import mean

import numpy as np

from src.utils.config import config


def paired(rows: list[dict], seed: int) -> list[dict]:
    """Bootstrap clean intents, averaging multiple variants within each intent."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["pipeline"]].append(row)
    results = []
    for name, group in groups.items():
        clean = {r["query_id"]: r for r in group if r["query_type"] == "clean"}
        variants = defaultdict(list)
        for row in group:
            if row["query_type"] == "noisy":
                key = row["clean_pair_id"]
                if (
                    key not in clean
                    or clean[key]["ground_truth_chunk_id"]
                    != row["ground_truth_chunk_id"]
                ):
                    raise ValueError(f"Unmatched pair in {name}: {key}")
                variants[key].append(int(row["rank"]))
        if not variants:
            raise ValueError(f"No matched questions for {name}")
        keys = sorted(variants)
        for metric, score in (
            ("Recall@5", lambda rank: float(0 < rank <= 5)),
            ("MRR", lambda rank: 1 / rank if rank else 0.0),
        ):
            a = np.array([score(int(clean[k]["rank"])) for k in keys])
            b = np.array([mean(map(score, variants[k])) for k in keys])
            delta = a - b
            rng = np.random.default_rng(seed)
            draws = rng.choice(delta, (10000, len(keys))).mean(axis=1)
            low, high = np.percentile(draws, [2.5, 97.5])
            results.append(
                {
                    "pipeline": name,
                    "metric": metric,
                    "intents": len(keys),
                    "variants": sum(map(len, variants.values())),
                    "clean": a.mean(),
                    "noisy": b.mean(),
                    "drop": delta.mean(),
                    "ci95_low": low,
                    "ci95_high": high,
                    "worse": int(sum(delta > 0)),
                    "better": int(sum(delta < 0)),
                    "unchanged": int(sum(delta == 0)),
                }
            )
    return results


def export(c) -> None:
    with (c.results / "manual_review.csv").open(encoding="utf8", newline="") as f:
        rows = paired(list(csv.DictReader(f)), c.seed)
    with (c.results / "paired_noise.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    export(config())
