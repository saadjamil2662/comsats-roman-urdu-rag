"""Batched, resumable COMSATS generation on a private Modal volume."""

import json
import random
import re
from pathlib import Path

import modal

app = modal.App("cui-roman-generation")
vol = modal.Volume.from_name("cui-roman-experiment", create_if_missing=True)
image = (
    modal.Image.from_registry("vllm/vllm-openai:v0.8.5.post1")
    .entrypoint([])
    .run_commands(
        "ln -sf $(which python3) /usr/local/bin/python",
        "python3 -m pip install rapidfuzz==3.13.0",
    )
    .env({"HF_HOME": "/store/cache", "VLLM_USE_V1": "0"})
)
base = Path("/store")
model = "Qwen/Qwen2.5-14B-Instruct"


@app.function(image=image, gpu="A100-80GB", volumes={"/store": vol}, timeout=14400)
def generate(chunks, guard, target):
    from rapidfuzz.distance import Levenshtein
    from vllm import LLM, SamplingParams

    def norm(s):
        return " ".join(re.findall(r"\w+", s.casefold()))

    def leaks(s):
        x = set(s.split())
        return any(
            Levenshtein.normalized_similarity(s, t) >= 0.9
            or len(x & set(t.split())) >= 0.9 * len(x | set(t.split()))
            for t in blocked
        )

    blocked = [norm(g["query_roman_urdu"]) for g in guard]
    path = base / "specific.jsonl"
    rows = (
        [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
    )
    texts = {r["chunk_id"]: r["text"] for r in chunks}
    seen = set()
    counts = dict.fromkeys(texts, 0)
    for r in rows:
        k = r["positive_chunk_id"]
        assert r["positive_text"] == texts[k]
        counts[k] += 1
        seen.add(norm(r["query_roman_urdu"]))
    print("Restored",len(seen),"min", min(counts.values()),flush=True)
    if min(counts.values()) >= target:
        (base / f"ready-{target}").write_text(json.dumps(counts))
        vol.commit()
        return counts
    llm = LLM(
        model=model,
        max_model_len=3072,
        seed=42+len(rows),
        enforce_eager=True,
        gpu_memory_utilization=0.86,
        max_num_seqs=176,
    )
    tok = llm.get_tokenizer()
    rng = random.Random(42 + len(rows))
    styles = [
        "an anxious applicant",
        "a curious parent",
        "a student asking a senior",
        "a friend texting another friend",
        "a prospective student comparing options",
        "a student confirming a detail",
        "a first generation applicant",
    ]
    stop = set(
        "with what when where which how should does from have that this they will there their into about your more than through must required need requirements minimum maximum criteria degree program course admission offered semester marks application students student only years university undergraduate programs bachelor science".split()
    )
    for iteration in range(240):
        batch = []
        for key, text in texts.items():
            jobs = max(10, 210 // sum(v < target for v in counts.values())) if min(counts.values()) < target else 0
            for j in range(min(jobs, (target - counts[key] + 1) // 2 + 4 if counts[key] < target else 0)):
                n = 3 if rng.random() < 0.8 else 2
                prompt = f"""Find eight short exact answer spans in this COMSATS excerpt. For EACH span write a specific standalone question that has that answer. IMPORTANT: explicitly include the name of the topic, qualification, subject, department or policy in English in BOTH questions, so a search engine can identify the document. Never use vague 'is mein' or 'this program'. Ask like {rng.choice(styles)} in Pakistan texting in Roman Urdu with English academic terms. Keep it fluent and concise. Vary phrasings of the same fact if needed. No speculation, no WHY questions, no facts from outside the paragraph. Use Latin letters only. Give a faithful English translation. Use casual WhatsApp abbreviations in {n} lines. Output only eight lines without numbering. Format examples (use the excerpt facts instead):
75% attendance | class mein kitni attendance zaroori hai? | What is the minimum class attendance?
15 March | fee jama krne ki last date kya hy? | What is the fee payment deadline?
admissions office | form kahan submit karna hoga? | Where should I submit the form?
Excerpt: {text}"""
                batch.append(
                    (
                        key,
                        tok.apply_chat_template(
                            [{"role": "user", "content": prompt}],
                            tokenize=False,
                            add_generation_prompt=True,
                        ),
                    )
                )
        if not batch:
            break
        results = llm.generate(
            [x[1] for x in batch],
            SamplingParams(temperature=0.86, top_p=0.95, max_tokens=540),
            use_tqdm=False,
        )
        before = len(seen)
        with path.open("a") as out:
            for (key, _), res in zip(batch, results):
                for line in res.outputs[0].text.splitlines():
                    if counts[key] >= target or line.count("|") != 2:
                        continue
                    span, q, e = [s.strip(' *"') for s in line.split("|")]
                    if len(norm(span)) < 2 or norm(span) not in norm(texts[key]):
                        continue
                    if len(set(norm(q).split())) < 4 or "why " in e.lower():
                        continue
                    q = re.sub(r"^\d+[.)]\s*", "", q)
                    s = norm(q)
                    topics = (
                        set(s.split())
                        & set(norm(e).split())
                        & set(norm(texts[key]).split())
                    ) - stop
                    if not any(len(t) >= 4 and not t.isdigit() for t in topics):
                        continue
                    if (
                        not 4 <= len(s.split()) <= 45
                        or not 3 <= len(e.split()) <= 50
                        or s in seen
                    ):
                        continue
                    if not (q + e).isascii() or not set(s.split()) & set(
                        "ki ka ke kya kia kese kaise kis kab kb mein me mai main se pe par ko hai hain ha hy h hn k liye aur ya kr kar mujhe kon kitna kitni kyun".split()
                    ):
                        continue
                    if leaks(s) or leaks(norm(e)):
                        continue
                    row = dict(
                        evidence_span=span,
                        query_roman_urdu=q,
                        english_query=e,
                        positive_chunk_id=key,
                        positive_text=texts[key],
                    )
                    print(json.dumps(row), file=out)
                    seen.add(s)
                    counts[key] += 1
        vol.commit()
        print("Accepted", len(seen), "min", min(counts.values()), flush=True)
        if before == len(seen) and iteration > 5:
            break
    if min(counts.values()) < target:
        raise RuntimeError(f"Generation incomplete, resume with same target: {counts}")
    (base / f"ready-{target}").write_text(json.dumps(counts))
    vol.commit()
    return counts


@app.local_entrypoint()
def main(target: int = 8):
    def read(path):
        return [
            json.loads(x)
            for x in Path(path).read_text(encoding="utf8").splitlines()
            if x.strip()
        ]

    assert 0 < target <= 1800
    guard = read("configs/provisional.jsonl") + read("data/gold_test/gold_test.jsonl")
    print(generate.remote(read("data/processed/chunks.jsonl"), guard, target))
