"""Run provisional stages in isolated volume directories, with resumable checkpoints."""

import json
import subprocess
import sys
from pathlib import Path

import modal

app = modal.App("cui-roman-training")
vol = modal.Volume.from_name("cui-roman-experiment", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install_from_requirements("requirements.txt")
    .env(
        {
            "HF_HOME": "/store/hf-train",
            "HF_HUB_DISABLE_XET": "1",
            "HF_HUB_DOWNLOAD_TIMEOUT": "180",
            "TOKENIZERS_PARALLELISM": "false",
            "TQDM_DISABLE": "1",
        }
    )
    .add_local_dir("src", "/work/src", ignore=["**/__pycache__/**"])
    .add_local_file("configs/config.yaml", "/work/configs/config.yaml")
)


@app.function(image=image, volumes={"/store": vol}, timeout=1200)
def prepare():
    from huggingface_hub import snapshot_download

    for name in [
        "intfloat/multilingual-e5-small",
        "google/flan-t5-base",
        "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
    ]:
        snapshot_download(
            name,
            allow_patterns=[
                "*.json",
                "*.safetensors",
                "*.model",
                "*.txt",
                "pytorch_model.bin",
            ],
            ignore_patterns=["onnx/*", "openvino/*", "**/onnx/*"],
        )
        print("Cached", name)
        vol.commit()


@app.function(
    image=image, gpu="L40S", volumes={"/store": vol}, timeout=43200, memory=32768
)
def stage(size, kind, chunks, guard):
    import yaml

    vol.reload()
    root = Path("/store") / f"provisional-{size}"
    data = root / "data"
    for d in ["processed", "synthetic_train", "gold_test"]:
        (data / d).mkdir(exist_ok=True, parents=True)
    config = yaml.safe_load(Path("/work/configs/config.yaml").read_text())
    config.update(
        data=str(data),
        models=str(root / "models"),
        results=str(root / "results"),
        batch_size=24 if kind == "reranker" else 8,
        accumulation=1 if kind == "reranker" else 2,
    )
    conf = Path("/work/job.yaml")
    conf.write_text(yaml.safe_dump(config))

    def run(module):
        subprocess.run(
            [sys.executable, "-u", "-m", "src." + module, "--config", str(conf)],
            cwd="/work",
            check=True,
        )

    marker = root / (kind + ".done")
    if marker.exists():
        return marker.read_text()
    if kind == "verify":
        test = """
from src.utils.config import config
from src.utils.seeding import release
from src.evaluation.run_benchmark import PIPELINES
import json, math
c=config()
results={}
for name in ['base-A','A','B','C','A+C']:
    model=PIPELINES[name](c)
    hits=model.search('Islamabad campus mein Computer Science offer hoti hai?',5)
    assert len(hits)==5 and all(math.isfinite(h.score) for h in hits)
    results[name]=[h.chunk_id for h in hits]
    print(name,results[name],flush=True)
    del model
    release()
(c.results/'verification.json').write_text(json.dumps(results))
"""
        subprocess.run(
            [sys.executable, "-c", test, "--config", str(conf)], cwd="/work", check=True
        )
    elif kind == "mine":
        from collections import Counter

        (data / "processed/chunks.jsonl").write_text(chunks)
        (data / "gold_test/gold_test.jsonl").write_text(guard)
        counts = Counter()
        with (
            open("/store/specific.jsonl") as f,
            (data / "synthetic_train/synthetic_pairs.jsonl").open("w") as out,
        ):
            for line in f:
                key = json.loads(line)["positive_chunk_id"]
                if counts[key] < size:
                    out.write(line)
                    counts[key] += 1
        assert (
            len(counts) == len(chunks.strip().splitlines())
            and min(counts.values()) == size
        ), counts
        run("data_gen.check_leakage")
        run("ingestion.build_indexes")
        run("data_gen.mine_hard_negatives")
    else:
        assert (root / "mine.done").exists()
        run("training.train_" + kind)
    marker.write_text(kind + " completed")
    vol.commit()
    return marker.read_text()


@app.function(image=image, timeout=86400, volumes={"/store": vol})
def pipeline(size: int, chunks: str, guard: str, wait: bool):
    """Keep the dependency chain on Modal after the local client disconnects."""
    if wait:
        import time

        for _ in range(500):
            vol.reload()
            if Path(f"/store/ready-{size}").exists():
                break
            time.sleep(30)
        else:
            raise TimeoutError("No complete generation, skipped training")
    print(stage.remote(size, "mine", chunks, guard), flush=True)
    calls = [
        stage.spawn(size, job, chunks, guard)
        for job in ("embedder", "rewriter", "reranker")
    ]
    return [call.get() for call in calls]


@app.local_entrypoint()
def main(size: int = 8, kind: str = "all", wait: bool = False):
    if kind == "prepare":
        prepare.remote()
        return
    chunks = Path("data/processed/chunks.jsonl").read_text(encoding="utf8")
    guard = (
        Path("configs/provisional.jsonl").read_text()
        + Path("data/gold_test/gold_test.jsonl").read_text()
    )
    stages = ["mine", "embedder", "rewriter", "reranker"]
    assert kind in stages + ["all", "verify"]
    if kind == "all":
        print(pipeline.remote(size, chunks, guard, wait))
    else:
        print(stage.remote(size, kind, chunks, guard))
