"""Paired query adaptation against all original frozen E5 passage vectors."""

import json
import random
import re

import torch
import torch.nn.functional as F
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein
from sentence_transformers import SentenceTransformer

from src.data_gen.check_leakage import normalize
from src.utils.config import read, save

ALIASES = {
    "hai": "hy",
    "hain": "hn",
    "mein": "me",
    "ki": "k",
    "aur": "or",
    "liye": "lye",
    "kya": "kia",
    "kar": "kr",
    "kitne": "ktne",
    "kitni": "ktni",
    "kaise": "kesy",
    "nahi": "ni",
    "kab": "kb",
    "admission": "admision",
    "course": "cors",
    "semester": "semstr",
    "university": "uni",
    "chahiye": "chahye",
    "program": "prgrm",
    "marks": "mrks",
    "student": "stdnt",
}


def perturb(q, rng):
    def edit(m):
        s = m[0].lower()
        if len(s) < 2 or rng.random() > 0.57:
            return m[0]
        if s in ALIASES and rng.random() < 0.88:
            return ALIASES[s]
        if len(s) < 4:
            return s
        if rng.random() < 0.74:
            return s[0] + re.sub("[aeiou]", "", s[1:-1]) + s[-1]
        i = rng.randrange(1, len(s) - 1)
        return s[:i] + s[i + 1 :]

    return re.sub("[a-zA-Z]+", edit, q)


def split(c, pairs, guard):
    rng = random.Random(c.seed)
    lookup = {r["query_roman_urdu"]: r["positive_chunk_id"] for r in read(pairs)}
    qs = sorted(lookup)
    assert len(qs) == 52200
    random.Random(c.seed).shuffle(qs)
    held = qs[:5220]
    blocked = [normalize(r["query_roman_urdu"]) for r in guard]
    sets = [set(s.split()) for s in blocked]

    def safe(s):
        a = set(s.split())
        if process.extractOne(
            s, blocked, scorer=Levenshtein.normalized_similarity, score_cutoff=0.9
        ):
            return False
        return not any(len(a & t) >= 0.9 * len(a | t) for t in sets)

    taken = {
        normalize(q) for q in (qs if getattr(c, "reserve_calibration", False) else held)
    }
    result = []
    for group in [held[:600], held[600:1000], qs[5220:]]:
        rows = []
        for q in group:
            noisy = perturb(q, rng)
            s = normalize(noisy)
            if s in taken or s == normalize(q) or not safe(s):
                continue
            taken.add(s)
            rows.append({"q": q, "noisy": noisy, "key": lookup[q]})
        result.append(rows)
    return result


def train(c, root, pairs, guard):
    calibration, valid, rows = split(c, pairs, guard)
    print(
        "calibration, validation, train",
        len(calibration),
        len(valid),
        len(rows),
        flush=True,
    )
    save(root / "calibration.jsonl", calibration)
    save(root / "augmented.jsonl", rows)
    save(root / "noise_valid.jsonl", valid)
    model = SentenceTransformer(str(c.models / "embedder_finetuned"), device="cuda")
    model.max_seq_length = 512
    docs = read(c.chunks)[: getattr(c, "training_passages", 29)]
    ids = {r["chunk_id"]: i for i, r in enumerate(docs)}
    qprefix, pprefix = c.prefixes[c.encoder]
    frozen = (
        model.encode(
            [pprefix + r["text"] for r in docs],
            convert_to_tensor=True,
            normalize_embeddings=True,
            batch_size=8,
        )
        .clone()
        .detach()
    )
    model.max_seq_length = 96

    def step(batch):
        raw = [qprefix + r[k] for k in ("q", "noisy") for r in batch]
        features = {k: v.cuda() for k, v in model.tokenize(raw).items()}
        labels = torch.tensor([ids[r["key"]] for r in batch], device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            emb = model(features)["sentence_embedding"]
        a, b = F.normalize(emb.float()).chunk(2)
        logits = torch.cat((a, b)) @ frozen.float().T * 50
        loss = (
            F.cross_entropy(logits, labels.repeat(2))
            + 0.5 * (1 - (a * b).sum(-1)).mean()
        )
        return loss, (logits.argmax(1) == labels.repeat(2)).float().view(2, -1).mean(1)

    opt = torch.optim.AdamW(model.parameters(), lr=8e-6)
    best = 1e9
    metrics = []
    for epoch in range(3):
        model.train()
        random.shuffle(rows)
        for i in range(0, len(rows), 64):
            opt.zero_grad(set_to_none=True)
            loss, _ = step(rows[i : i + 64])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if i % 12800 == 0:
                print("D", epoch + 1, i, float(loss), flush=True)
        model.eval()
        with torch.no_grad():
            checks = [step(valid[i : i + 64]) for i in range(0, len(valid), 64)]
            score = float(torch.stack([l for l, _ in checks]).mean())
            acc = torch.stack([s for _, s in checks]).mean(0).tolist()
        metrics.append({"epoch": epoch + 1, "loss": score, "accuracy": acc})
        print(metrics[-1], flush=True)
        if score < best:
            model.save(str(root / "noise_encoder"))
            best = score
    (root / "D.json").write_text(json.dumps(metrics))
