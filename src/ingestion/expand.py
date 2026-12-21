"""Expand the historical guide with registrar documents. Keep original IDs."""

import hashlib
import json

import pymupdf
from transformers import AutoTokenizer

from src.ingestion.parse_and_chunk import windows
from src.utils.config import ROOT, read, save

PAGES = {
    "Graduate2025": [*range(11, 66), *range(67, 85), *range(146, 156)],
    "Migration": [1, 2, 3],
    "Deficiency": [1],
    "MSAdmission": [1, 2],
    "IslamicCourse": [1],
    "UGPolicy": list(range(5, 17)),
    "Plagiarism": list(range(5, 29)),
}


def main():
    root = ROOT / "expanded"
    sources = json.loads((root / "sources.json").read_text())
    rows = read(ROOT / "data/processed/chunks.jsonl")
    tok = AutoTokenizer.from_pretrained(str(ROOT / "models/e5"))
    manifest = {}
    seen = set()
    for name, pages in PAGES.items():
        pdf = root / "raw" / (name + ".pdf")
        start = len(rows)
        with pymupdf.open(pdf) as d:
            for page in pages:
                t = " ".join(d[page - 1].get_text(sort=True).split())
                if len(t) < 250 or t in seen:
                    continue
                seen.add(t)
                spans = tok(
                    t,
                    add_special_tokens=False,
                    return_offsets_mapping=True,
                    verbose=False,
                )["offset_mapping"]
                for n, s in enumerate(windows(spans, 320, 50)):
                    if len(s) < 75:
                        continue
                    rows.append(
                        dict(
                            chunk_id=f"{name}:p{page}:{n}",
                            source_pdf=pdf.name,
                            page_num=page,
                            text=t[s[0][0] : s[-1][1]],
                            token_count=len(s),
                        )
                    )
        manifest[name] = dict(
            url=sources[name],
            sha256=hashlib.sha256(pdf.read_bytes()).hexdigest(),
            chunks=len(rows) - start,
        )
    save(root / "processed/chunks.jsonl", rows)
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(len(rows), {n: r["chunks"] for n, r in manifest.items()})


if __name__ == "__main__":
    main()
