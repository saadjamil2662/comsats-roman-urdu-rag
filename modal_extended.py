"""Run D, E and the nine-way expanded experiment on Modal."""

import sys
from pathlib import Path

import modal

app = modal.App("cui-expanded-de")
vol = modal.Volume.from_name("cui-roman-experiment")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install_from_requirements("requirements.txt")
    .env(
        {
            "HF_HOME": "/store/hf-train",
            "HF_HUB_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    .add_local_dir("src", "/work/src", ignore=["**/__pycache__/**"])
    .add_local_file("configs/config.yaml", "/work/configs/config.yaml")
)


@app.function(
    image=image, gpu="L40S", volumes={"/store": vol}, timeout=10800, memory=24576
)
def prepare(chunks, guard):
    import yaml

    sys.path.insert(0, "/work")
    from src.ingestion.build_indexes import build
    from src.retrieval.adaptive import Adaptive
    from src.training.noise import train
    from src.utils.config import config
    from src.utils.seeding import release

    root = Path("/store/expanded-v1")
    old = Path("/store/provisional-1800")
    settings = yaml.safe_load(Path("/work/configs/config.yaml").read_text())
    settings.update(
        data=str(root), models=str(old / "models"), results=str(root / "results")
    )
    Path("/tmp/job.yaml").write_text(yaml.safe_dump(settings))
    sys.argv = ["job", "--config", "/tmp/job.yaml"]
    c = config()
    if c.chunks.exists():
        assert c.chunks.read_bytes() == chunks
    else:
        c.chunks.write_bytes(chunks)
    if not (root / "D.json").exists():
        build(c)
        build(c, True)
        release()
        train(c, root, old / "data/synthetic_train/synthetic_pairs.jsonl", guard)
        vol.commit()
        release()
    if not (root / "E.json").exists():
        Adaptive(c, fit=True).fit(c)
        vol.commit()
    print("D and E complete", flush=True)


@app.local_entrypoint()
def main():
    import json

    prepare.remote(
        Path("expanded/processed/chunks.jsonl").read_bytes(),
        [
            json.loads(x)
            for x in Path("data/gold_test/gold_test.jsonl").read_text().splitlines()
        ],
    )
