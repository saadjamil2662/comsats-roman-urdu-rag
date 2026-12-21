"""Optional GPU jobs. Only upload the explicitly listed training inputs."""

import subprocess
import sys
from pathlib import Path

import modal

app = modal.App("roman-urdu-rag")
volume = modal.Volume.from_name("roman-urdu-models", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install_from_requirements("requirements.txt")
    .add_local_dir("src", "/work/src", ignore=["**/__pycache__/**"])
    .add_local_file("configs/config.yaml", "/work/configs/config.yaml")
)


@app.function(image=image, gpu="T4", timeout=86400, volumes={"/artifacts": volume})
def train(stage: str) -> None:
    root = Path("/work")
    for name in ("models", "data"):
        (Path("/artifacts") / name).mkdir(exist_ok=True)
        path = root / name
        if not path.exists():
            path.symlink_to(Path("/artifacts") / name, target_is_directory=True)
    try:
        subprocess.run(
            [sys.executable, "-m", f"src.training.train_{stage}"], cwd=root, check=True
        )
    finally:
        volume.commit()


@app.local_entrypoint()
def main(stage: str = "all"):
    stages = ["embedder", "rewriter", "reranker"]
    if stage not in stages + ["all"]:
        raise ValueError(stage)
    files = [
        "processed/chunks.jsonl",
        "gold_test/gold_test.jsonl",
        "synthetic_train/synthetic_pairs.jsonl",
        "synthetic_train/reranker_train.jsonl",
    ]
    for name in files:
        path = Path("data") / name
        if not path.is_file() or not path.read_text(encoding="utf8").strip():
            raise ValueError(f"Missing training input: {path}")
    with volume.batch_upload(force=True) as batch:
        for name in files:
            batch.put_file(Path("data") / name, "/data/" + name)
    for name in stages if stage == "all" else [stage]:
        train.remote(name)
