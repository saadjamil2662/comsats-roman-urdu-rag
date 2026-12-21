"""Evaluate sequentially, persisting each query for optional resume."""

import argparse
import csv
import hashlib
import os

from src.data_gen.check_leakage import check, gold
from src.evaluation.faithfulness import judge
from src.evaluation.metrics import summarize
from src.evaluation.paired_noise import export
from src.rag.generator import answer, context
from src.retrieval.baseline_hyde import HyDE
from src.retrieval.baseline_translate import Translate
from src.retrieval.dense_retriever import Dense
from src.retrieval.rerank_retriever import Rerank
from src.retrieval.rewriter_retriever import Rewrite
from src.utils.config import append, config, read, save
from src.utils.seeding import release

PIPELINES = {
    "base-A": Dense,
    "base-B": Translate,
    "base-C": HyDE,
    "A": lambda c: Dense(c, True),
    "B": Rewrite,
    "C": Rerank,
    "A+C": lambda c: Rerank(c, True),
}


def evaluate(c, name: str, test: list[dict]) -> list[dict]:
    path = c.results / f"{name}.jsonl"
    fingerprint = hashlib.sha256(
        c.gold.read_bytes()
        + c.chunks.read_bytes()
        + c.config.read_bytes()
        + str((c.mock, os.getenv("LLM_MODEL"))).encode()
    ).hexdigest()
    if c.resume and path.exists():
        rows = read(path)
        if any(r["run"] != fingerprint for r in rows):
            raise ValueError("Run inputs changed. Restart without --resume")
    else:
        rows = []
        save(path, rows)
    done = {r["query_id"] for r in rows}
    model = PIPELINES[name](c)
    for i in range(5):
        model.search(test[i % len(test)]["query_roman_urdu"], c.top_k)
    for r in test:
        if r["query_id"] in done:
            continue
        q = r["query_roman_urdu"]
        hits, ms = model.retrieve(q, c.top_k)
        ids = [h.chunk_id for h in hits]
        target = r["ground_truth_chunk_id"]
        top = hits[: c.context_k]
        evidence = context(top)
        response = answer(c, q, top)
        row = dict(
            r,
            run=fingerprint,
            pipeline=name,
            rank=ids.index(target) + 1 if target in ids else 0,
            latency_ms=ms,
            evidence=evidence,
            answer=response,
            retrieved_ids=ids,
            faithfulness=judge(c, evidence, response),
            mock=c.mock,
            manual_score="",
        )
        append(path, row)
        rows.append(row)
    return rows


def benchmark(c) -> None:
    if (
        c.smoke_test
        and not (c.proc / "faiss_finetuned.index").exists()
        and any(name in ("A", "A+C") for name in c.pipelines)
    ):
        from src.smoke import prepare

        prepare(c)
    test = gold(c)
    if {r["query_type"] for r in test} != {"clean", "noisy"}:
        raise ValueError("Provide both clean and noisy queries")
    if c.pairs.exists():
        check(c, c.labels.exists())
    tables, review = [], []
    for name in c.pipelines:
        rows = evaluate(c, name, test)
        review.extend(rows)
        tables.extend(summarize(name, rows))
        release()
    write_results(c, tables, review)


def write_results(c, tables: list[dict], review: list[dict]) -> None:
    for filename, data in (("results", tables), ("manual_review", review)):
        with (c.results / (filename + ".csv")).open(
            "w", encoding="utf8", newline=""
        ) as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    export(c)
    with (c.results / "results.md").open("w", encoding="utf8") as f:
        print("#", "Mock run" if c.mock else "Benchmark", f"(MRR@{c.top_k})\n", file=f)
        print("| " + " | ".join(tables[0]) + " |", file=f)
        print("|" + "---|" * len(tables[0]), file=f)
        for row in tables:
            print(
                "| "
                + " | ".join(
                    f"{v:.4f}" if isinstance(v, float) else str(v) for v in row.values()
                )
                + " |",
                file=f,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pipelines", nargs="+", choices=PIPELINES, default=list(PIPELINES))
    p.add_argument("--resume", action="store_true")
    benchmark(config(p))
