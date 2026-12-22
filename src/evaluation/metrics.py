"""Single-relevant-document metrics at the configured retrieval depth."""

import numpy as np


def metrics(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("Empty evaluation subset")
    rank = [r["rank"] for r in rows]
    latency = [r["latency_ms"] for r in rows]
    return {
        "n": len(rows),
        "Recall@1": np.mean([x == 1 for x in rank]),
        "Recall@3": np.mean([0 < x <= 3 for x in rank]),
        "Recall@5": np.mean([0 < x <= 5 for x in rank]),
        "MRR": np.mean([1 / x if x else 0 for x in rank]),
        "mean_ms": np.mean(latency),
        "p95_ms": np.percentile(latency, 95),
        "faithfulness": np.mean([r["faithfulness"] for r in rows]),
    }


def summarize(name: str, rows: list[dict]) -> list[dict]:
    out = [
        dict(
            pipeline=name,
            subset=s,
            **metrics([r for r in rows if s == "overall" or r["query_type"] == s]),
        )
        for s in ("overall", "clean", "noisy")
    ]
    for row in out:
        for key in ("Recall@5", "MRR"):
            row[key + "_drop"] = out[1][key] - out[2][key]
    return out
