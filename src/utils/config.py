"""Shared CLI and atomic JSONL storage."""

import argparse
import json
from collections.abc import Iterable
from pathlib import Path
from types import SimpleNamespace

import yaml
from dotenv import load_dotenv

from src.utils.seeding import seed

ROOT = Path(__file__).resolve().parents[2]


def config(parser: argparse.ArgumentParser | None = None) -> SimpleNamespace:
    p = parser or argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=ROOT / "configs/config.yaml")
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--mock-llm", action="store_true")
    args = p.parse_args()
    load_dotenv(ROOT / ".env")
    c = SimpleNamespace(**yaml.safe_load(args.config.read_text()), **vars(args))
    c.mock = c.smoke_test or c.mock_llm
    root = ROOT / ".smoke" if c.smoke_test else ROOT
    for key in ("data", "models", "results"):
        path = Path(getattr(c, key))
        setattr(c, key, root / (path.name if c.smoke_test else path))
    c.raw = c.data / "raw_pdfs"
    c.proc = c.data / "processed"
    c.train = c.data / "synthetic_train"
    c.gold = c.data / "gold_test/gold_test.jsonl"
    c.chunks = c.proc / "chunks.jsonl"
    c.pairs = c.train / "synthetic_pairs.jsonl"
    c.labels = c.train / "reranker_train.jsonl"
    local = c.models / "e5"
    if not c.smoke_test and not local.exists():
        local = ROOT / "models" / "e5"
    c.encoder_path = (
        str(local)
        if c.encoder == "intfloat/multilingual-e5-small"
        and (local / "tokenizer.json").exists()
        else c.encoder
    )
    for path in (c.raw, c.proc, c.train, c.gold.parent, c.models, c.results):
        path.mkdir(parents=True, exist_ok=True)
    seed(c.seed)
    return c


def read(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf8").splitlines()
        if line.strip()
    ]


def save(path: Path, rows: Iterable[dict]) -> None:
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def append(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf8") as f:
        print(json.dumps(row, ensure_ascii=False), file=f)
