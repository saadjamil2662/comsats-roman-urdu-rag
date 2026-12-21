"""Extract page-local windows with stable, one-based page references."""

import hashlib
import re
import shutil
from collections.abc import Iterator

import pymupdf

from src.utils.config import ROOT, config, save

SAMPLES = [
    "attendance policy. Students must attend 80 percent of classes.",
    "refund policy. Refund requests are due within seven days.",
    "library policy. The library closes at six.",
    "probation policy. Probation begins below a 2.0 GPA.",
    "scholarship policy. Scholarship applications open in May.",
    "parking policy. Parking permits cost ten dollars.",
    "hostel policy. Hostel registration starts in April.",
    "transport policy. Transport runs on weekdays.",
    "exams policy. Exams start in June.",
    "admission policy. Admission requires a diploma.",
]


def windows(ids: list, size: int, overlap: int) -> Iterator[list]:
    if not 0 <= overlap < size:
        raise ValueError("Require 0 <= overlap < size")
    for start in range(0, len(ids), size - overlap):
        yield ids[start : start + size]
        if start + size >= len(ids):
            break


def campus_text(page, number: int, c) -> str:
    """Preserve Islamabad marks lost by ordinary PDF text extraction."""
    if number not in c.campus_pages:
        return ""
    if number == 11:
        lines = [s.strip() for s in page.get_text().splitlines()]
        names = lines[lines.index("Agriculture") : lines.index("01")]
        names += ["Architecture", "Design", "Interior Design", "Fine Arts"]
        if len(names) != 42:
            raise ValueError("Review page 11 program table")
        return (
            "COMSATS Islamabad campus undergraduate programs offered in 2024-25: "
            + ", ".join(names[i - 1] for i in c.campus_program_rows)
        )
    if number == 41:
        return page.get_text().split("Abbottabad")[0]
    return page.get_text(sort=True)


def parse(c) -> None:
    if c.smoke_test:
        with pymupdf.open() as doc:
            for line in SAMPLES:
                doc.new_page().insert_text((72, 72), line)
            doc.save(c.raw / "sample.pdf")
        shutil.copyfile(ROOT / "data/gold_test/gold_test_template.jsonl", c.gold)
    else:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(c.encoder_path, use_fast=True)
    rows = []
    for pdf in sorted(c.raw.glob("*.pdf")):
        campus = pdf.name == c.campus_pdf
        if (
            campus
            and hashlib.sha256(pdf.read_bytes()).hexdigest()
            != "1a32dd36ea7809a5d29144b2603f184f8a1880ff327de0f534ea9193d01cc0b0"
        ):
            raise ValueError(
                "Campus guide changed. Verify the page selection and program table."
            )
        with pymupdf.open(pdf) as doc:
            for number, page in enumerate(doc, 1):
                raw = (
                    campus_text(page, number, c) if campus else page.get_text(sort=True)
                )
                text = " ".join(raw.split())
                if not text:
                    continue
                if c.smoke_test:
                    spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
                else:
                    spans = tokenizer(
                        text,
                        add_special_tokens=False,
                        return_offsets_mapping=True,
                        verbose=False,
                    )["offset_mapping"]
                for i, part in enumerate(windows(spans, c.chunk_size, c.overlap)):
                    rows.append(
                        {
                            "chunk_id": f"{pdf.stem}:p{number}:{i}",
                            "source_pdf": pdf.name,
                            "page_num": number,
                            "text": text[part[0][0] : part[-1][1]],
                            "token_count": len(part),
                        }
                    )
    if not rows:
        raise ValueError(f"No text in {c.raw}. Check PDFs or run OCR.")
    save(c.chunks, rows)
    print(len(rows), "chunks")


if __name__ == "__main__":
    parse(config())
