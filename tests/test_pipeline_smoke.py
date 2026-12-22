"""Numerical invariants and an offline, isolated full experiment."""

import csv
import sys

import pytest

from src.data_gen.check_leakage import similar
from src.evaluation.metrics import summarize
from src.ingestion.parse_and_chunk import windows


def test_metrics():
    rows = [
        {
            "rank": r,
            "latency_ms": i + 1,
            "faithfulness": 1,
            "query_type": "clean" if i < 2 else "noisy",
        }
        for i, r in enumerate([1, 5, 2, 0])
    ]
    overall, clean, noisy = summarize("A", rows)
    assert overall["Recall@1"] == 0.25
    assert overall["Recall@5"] == 0.75
    assert overall["MRR"] == pytest.approx(0.425)
    assert overall["mean_ms"] == 2.5
    assert overall["p95_ms"] == pytest.approx(3.85)
    assert overall["Recall@5_drop"] == 0.5
    assert overall["MRR_drop"] == pytest.approx(0.35)
    assert clean["MRR"] == 0.6 and noisy["MRR"] == 0.25


def test_windows():
    a, b, c = windows(list(range(1000)), 450, 50)
    assert list(map(len, (a, b, c))) == [450, 450, 200]
    assert a[-50:] == b[:50] and b[-50:] == c[:50]
    with pytest.raises(ValueError):
        list(windows([], 50, 50))


def test_paired_noise():
    from src.evaluation.paired_noise import paired

    def row(key, rank, parent=None):
        return {
            "pipeline": "A",
            "query_id": key,
            "ground_truth_chunk_id": "x",
            "rank": rank,
            "clean_pair_id": parent,
            "query_type": "noisy" if parent else "clean",
        }

    rows = [
        row("a", 1),
        row("b", 0),
        row("unpaired", 1),
        row("n1", 0, "a"),
        row("n2", 2, "a"),
        row("n3", 1, "b"),
    ]
    recall, mrr = paired(rows, 42)
    assert recall["intents"] == 2 and recall["variants"] == 3
    assert recall["drop"] == -0.25
    assert mrr["drop"] == -0.125
    with pytest.raises(ValueError):
        paired([row("orphan", 2, "missing")], 42)


def test_leakage():
    q = "Admission ki last date kya hai?"
    assert similar(q, q.upper(), 0.9)
    assert similar(q, "Admision ki last date kya hai", 0.9)
    assert similar(q, "last date admission ki kya hai", 0.9)
    assert not similar(q, "library kab khulti hai", 0.9)


def test_pipeline(tmp_path, monkeypatch):
    import shutil

    import src.utils.config as cfg
    from app.demo_gradio import demo
    from src.smoke import smoke

    root = cfg.ROOT
    for name in ["configs/config.yaml", "data/gold_test/gold_test_template.jsonl"]:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / name, tmp_path / name)
    monkeypatch.setattr(cfg, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["test", "--smoke-test", "--mock-llm"])
    c = cfg.config()
    smoke(c)
    assert len(cfg.read(c.pairs)) == 20
    assert len(cfg.read(c.labels)) == 80
    assert (c.proc / "faiss_finetuned.index").exists()
    with (c.results / "results.csv").open() as f:
        rows = list(csv.DictReader(f))
        assert len(rows) == 9 and {r["pipeline"] for r in rows} == {"C", "D", "E"}
    assert len(list(c.results.glob("*.png"))) == 3
    assert demo(c).get_api_info()
