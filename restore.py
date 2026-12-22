"""Fetch verified v1 model and data archives. Run with Python 3.11+."""

import hashlib
import shutil
import urllib.request
import zipfile
from pathlib import Path

root = Path(__file__).resolve().parent
cache = root / ".runtime" / "packages"
cache.mkdir(parents=True, exist_ok=True)
url = (
    "https://github.com/saadjamil2662/comsats-roman-urdu-rag/releases/download/v1.0.0/"
)
for line in (root / "SHA256SUMS").read_text().splitlines():
    digest, name = line.split()
    target = cache / name
    if not target.exists():
        print("Fetching", name, flush=True)
        with (
            urllib.request.urlopen(url + name, timeout=180) as src,
            target.with_suffix(".part").open("wb") as dst,
        ):
            shutil.copyfileobj(src, dst)
        target.with_suffix(".part").replace(target)
    with target.open("rb") as data:
        if hashlib.file_digest(data, "sha256").hexdigest() != digest:
            raise ValueError(f"Invalid checksum. Check {target} before retrying.")
    with zipfile.ZipFile(target) as bundle:
        for item in bundle.namelist():
            if not (root / item).resolve().is_relative_to(root / "split_run"):
                raise ValueError(item)
        bundle.extractall(
            root, members=[f for f in bundle.namelist() if "rewriter_lora" not in f]
        )
    print("Restored", name)
