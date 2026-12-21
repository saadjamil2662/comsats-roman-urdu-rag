"""Resumable six-document fitting. Restore the two reserved documents only for search."""

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import modal

app = modal.App("cui-split-fit")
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
root = Path("/store/split-v2")
abc = ("embedder", "rewriter", "reranker")


@app.function(
    image=image, gpu="L40S", volumes={"/store": vol}, timeout=18000, memory=32768
)
def stage(job, token, raw=b"", questions=None):
    import yaml

    vol.reload()
    marker = root / (job + ".done")

    def ready(k):
        path = root / (k + ".done")
        if not path.exists():
            return False
        assert path.read_text() == token
        return True

    if ready(job):
        return job + " already completed"
    print("Starting", job, flush=True)
    sys.path.insert(0, "/work")
    from src.ingestion.build_indexes import build
    from src.utils.config import config, read, save

    settings = yaml.safe_load(Path("/work/configs/config.yaml").read_text())
    settings.update(
        data=str(root / "data"),
        models=str(root / "models"),
        results=str(root / "results"),
        reserve_calibration=True,
        training_passages=242,
        rewriter_batch=16,
        batch_size=24 if job == "reranker" else 8,
        accumulation=2 if job == "embedder" else 1,
    )
    conf = Path("/tmp/" + job + ".yaml")
    conf.write_text(yaml.safe_dump(settings))
    sys.argv = ["fit", "--config", str(conf)]
    c = config()
    if job == "mine":
        from src.data_gen.mine_hard_negatives import mine
        from src.data_gen.split_pool import curate

        c.chunks.write_bytes(raw)
        docs = read(c.chunks)
        ids = {d["chunk_id"] for d in docs}
        assert len(ids) == 242 and all(
            d["source_pdf"] not in ("Migration.pdf", "Plagiarism.pdf") for d in docs
        )
        save(c.gold, [r for r in questions if r["ground_truth_chunk_id"] in ids])
        audit = curate(
            c,
            [r["query_roman_urdu"] for r in questions],
            root / "pool0.jsonl",
            Path("/store/provisional-1800/data/synthetic_train/synthetic_pairs.jsonl"),
        )
        audit["token"] = token
        (root / "selection.json").write_text(json.dumps(audit, indent=2))
        build(c)
        print("Mining", flush=True)
        mine(c)
        allowed = {r["text"] for r in docs}
        with c.labels.open() as f:
            for i, line in enumerate(f, 1):
                assert json.loads(line)["chunk_text"] in allowed
        assert i == 208800
    elif job in abc:
        assert ready("mine") and len(read(c.chunks)) == 242
        subprocess.run(
            [
                sys.executable,
                "-u",
                "-m",
                "src.training.train_" + job,
                "--config",
                str(conf),
            ],
            cwd="/work",
            check=True,
        )
        states = list(
            (c.models / (job + "_checkpoints")).glob("checkpoint-*/trainer_state.json")
        )
        best = max(states, key=lambda p: int(p.parent.name.split("-")[-1]))
        (c.results / (job + ".json")).write_bytes(best.read_bytes())
    elif job == "D":
        from src.training.noise import train

        assert ready("embedder") and len(read(c.chunks)) == 242
        train(c, c.data, c.pairs, questions)
    elif job == "E":
        from src.retrieval.adaptive import Adaptive

        assert all(ready(k) for k in (*abc, "D")) and len(read(c.chunks)) == 242
        Adaptive(c, fit=True).fit(c)
    else:
        assert job == "index" and ready("E")
        archive = c.data / "train_chunks.jsonl"
        if not archive.exists():
            archive.write_bytes(c.chunks.read_bytes())
        c.chunks.write_bytes(raw)
        seen = read(archive)
        assert len(seen) == 242 and len(read(c.chunks)) == 292
        assert seen == [
            r
            for r in read(c.chunks)
            if r["source_pdf"] not in ("Migration.pdf", "Plagiarism.pdf")
        ]
        build(c)
        build(c, True)
    marker.write_text(token)
    vol.commit()
    return job + " completed"


@app.function(image=image, timeout=36000, volumes={"/store": vol})
def pipeline(train, corpus, test):
    token = hashlib.sha256(train + corpus + test).hexdigest()
    questions = [json.loads(x) for x in test.splitlines()]
    assert len(questions) == 185
    for _ in range(230):
        vol.reload()
        with (root / "pool0.jsonl").open() as f:
            n = sum(1 for line in f)
        if n == 44000:
            break
        time.sleep(60)
    else:
        raise TimeoutError("Waiting for generation")
    print(stage.remote("mine", token, train, questions), flush=True)
    calls = [stage.spawn(k, token) for k in abc]
    print(calls[0].get(), flush=True)
    d = stage.spawn(
        "D",
        token,
        questions=[{"query_roman_urdu": r["query_roman_urdu"]} for r in questions],
    )
    for call in calls[1:] + [d]:
        print(call.get(), flush=True)
    print(stage.remote("E", token), flush=True)
    print(stage.remote("index", token, corpus), flush=True)
    print(export.remote(test), flush=True)
    return token


@app.function(image=image, timeout=1800, volumes={"/store": vol}, memory=8192)
def export(test):
    import zipfile

    import yaml

    vol.reload()
    sys.path.insert(0, "/work")
    from src.data_gen.audit_split import audit
    from src.utils.config import config, read, save

    settings = yaml.safe_load(Path("/work/configs/config.yaml").read_text())
    settings.update(
        data=str(root / "data"),
        models=str(root / "models"),
        results=str(root / "results"),
    )
    conf = Path("/tmp/export.yaml")
    conf.write_text(yaml.safe_dump(settings))
    sys.argv = ["audit", "--config", str(conf)]
    c = config()
    (root / "eval.jsonl").write_bytes(test)
    (root / "train_chunks.jsonl").write_bytes(
        (c.data / "train_chunks.jsonl").read_bytes()
    )
    save(
        root / "held_chunks.jsonl",
        [
            r
            for r in read(c.chunks)
            if r["source_pdf"] in ("Migration.pdf", "Plagiarism.pdf")
        ],
    )
    audit(c, root)
    with zipfile.ZipFile(
        root / "training.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=2
    ) as z:
        for folder in (c.data, c.results):
            for path in folder.rglob("*"):
                if (
                    path.is_file()
                    and "noise_encoder" not in path.parts
                    and "gold_test" not in path.parts
                ):
                    z.write(path, path.relative_to(root))
        for name in ("selection.json", "audit.json"):
            z.write(root / name, name)
        z.write(root / "eval.jsonl", "data/gold_test/gold_test.jsonl")
    vol.commit()
    return (root / "audit.json").read_text()


@app.local_entrypoint()
def main():
    print(
        pipeline.remote(
            Path("split_run/train_chunks.jsonl").read_bytes(),
            Path("expanded/processed/chunks.jsonl").read_bytes(),
            Path("split_run/eval.jsonl").read_bytes(),
        )
    )
