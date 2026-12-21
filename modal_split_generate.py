"""Generate grounded candidates exclusively from the six allowed documents."""

import json
import random
import re
from collections import Counter
from pathlib import Path

import modal

app = modal.App("cui-split-generate")
vol = modal.Volume.from_name("cui-roman-experiment")
image = (
    modal.Image.from_registry("vllm/vllm-openai:v0.8.5.post1")
    .entrypoint([])
    .run_commands(
        "ln -sf $(which python3) /usr/local/bin/python",
        "python3 -m pip install rapidfuzz==3.13.0",
    )
    .env({"HF_HOME": "/store/cache", "VLLM_USE_V1": "0"})
)


@app.function(
    image=image,
    gpu="A100-80GB",
    volumes={"/store": vol},
    timeout=10800,
    max_containers=1,
)
def shard(part, rows, target):
    from vllm import LLM, SamplingParams

    assert all(r["source_pdf"] not in ("Migration.pdf", "Plagiarism.pdf") for r in rows)
    dest = Path("/store/split-v2")
    dest.mkdir(exist_ok=True)
    path = dest / f"pool{part}.jsonl"

    def norm(s):
        return " ".join(re.findall(r"\w+", s.lower()))

    texts = {r["chunk_id"]: r["text"] for r in rows}
    seen = set()
    counts = Counter()
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            seen.add(norm(r["query_roman_urdu"]))
            counts[r["positive_chunk_id"]] += 1
    if len(seen) >= target:
        return len(seen)
    rng = random.Random(621 + part + len(seen))
    engine = LLM(
        model="Qwen/Qwen2.5-14B-Instruct",
        seed=811 + part + len(seen),
        max_model_len=2304,
        max_num_seqs=192,
        gpu_memory_utilization=0.88,
        enforce_eager=True,
    )
    tok = engine.get_tokenizer()
    styles = [
        "a new applicant",
        "a parent",
        "a senior advising a friend",
        "a student asking a teacher",
        "a classmate on WhatsApp",
        "a student confirming a deadline",
        "a Pakistani student asking the department office",
    ]
    focus = [
        "eligibility",
        "responsibilities",
        "specific numbers",
        "timing",
        "rules",
        "exceptions",
        "practical steps",
        "course names",
        "documents or forms",
        "approval process",
    ]
    weights = {r["chunk_id"]: min(320, r["token_count"]) for r in rows}
    attempts = Counter()
    for it in range(150):
        if len(seen) >= target:
            break
        batch = []
        reserved = Counter()
        for _ in range(min(192, (target - len(seen)) // 3 + 15)):
            # Keep short forms from stalling the run if they yield few usable questions.
            key = min(
                texts,
                key=lambda k: (
                    (counts[k] + attempts[k] * 2 + 4 * reserved[k] + rng.random() * 5)
                    / weights[k]
                ),
            )
            reserved[key] += 1
            attempts[key] += 1
            title = key.split(":")[0]
            prompt = f"""Write 8 independent search questions answerable directly from this COMSATS Islamabad document ({title}). Pick specific facts, prioritizing {rng.choice(focus)} where present. Ask in natural Pakistani Roman Urdu with English academic terms as {rng.choice(styles)}. Include a precise topic or program name from the excerpt in both queries. Make three lines informal with WhatsApp spelling errors, dropped vowels or abbreviations. Write the equivalent English question faithfully. Use Latin letters. No speculation. Skip meaningless OCR artifacts, signature lists, blank fields and unclear facts. Return fewer lines when necessary. Only output rows, without numbering:
short exact answer quote from text | Roman Urdu question | English question
Example of format only:
three semesters | research proposal kitne semesters mein dena hai? | How many semesters are allowed for the research proposal?
Text: {texts[key]}"""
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
        results = engine.generate(
            [p for k, p in batch],
            SamplingParams(temperature=0.85, top_p=0.95, max_tokens=520),
            use_tqdm=False,
        )
        with path.open("a") as out:
            for (key, _), response in zip(batch, results):
                doc = norm(texts[key])
                for line in response.outputs[0].text.splitlines():
                    if len(seen) >= target:
                        break
                    if line.count("|") != 2:
                        continue
                    span, q, e = [x.strip(' *"') for x in line.split("|")]
                    span = re.sub(r"^\d+[.)]\s*", "", span)
                    s = norm(q)
                    if len(norm(span)) < 2 or norm(span) not in doc or len(span) > 230:
                        continue
                    if (
                        not 4 <= len(s.split()) <= 45
                        or not 3 <= len(e.split()) <= 50
                        or s in seen
                    ):
                        continue
                    if not (q + e).isascii() or not set(s.split()) & {
                        "ki",
                        "ka",
                        "ke",
                        "kya",
                        "kia",
                        "kese",
                        "kaise",
                        "kis",
                        "kab",
                        "kb",
                        "mein",
                        "me",
                        "mai",
                        "main",
                        "se",
                        "pe",
                        "par",
                        "ko",
                        "hai",
                        "hain",
                        "ha",
                        "hy",
                        "h",
                        "hn",
                        "k",
                        "liye",
                        "aur",
                        "ya",
                        "kr",
                        "kar",
                        "mujhe",
                        "kon",
                        "kitna",
                        "kitni",
                        "kyun",
                        "tak",
                        "hona",
                        "sakta",
                        "hota",
                    }:
                        continue
                    if not any(
                        len(w) >= 4 and w.isalpha()
                        for w in set(s.split())
                        & set(norm(e).split())
                        & set(doc.split())
                    ):
                        continue
                    if re.search(
                        r"\b(example of format|roman urdu|excerpt|ocr)\b", e.lower()
                    ):
                        continue
                    seen.add(s)
                    counts[key] += 1
                    print(
                        json.dumps(
                            {
                                "query_roman_urdu": q,
                                "english_query": e,
                                "positive_chunk_id": key,
                                "evidence_span": span,
                            }
                        ),
                        file=out,
                    )
        vol.commit()
        print("pool", part, len(seen), "covered", len(counts), flush=True)
    assert len(seen) >= target
    return len(seen)


@app.local_entrypoint()
def main(target: int = 44000):
    rows = [
        json.loads(x)
        for x in Path("split_run/train_chunks.jsonl")
        .read_text(encoding="utf8")
        .splitlines()
    ]
    assert len(rows) == 242
    random.Random(42).shuffle(rows)
    assert 0 < target <= 44000
    print(
        shard.remote(
            0,
            [r for r in rows if not r["chunk_id"].startswith("Undergraduate-Guide")],
            target,
        )
    )
