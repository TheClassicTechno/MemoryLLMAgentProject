"""Assemble a private candidate from an allowlist. Exclude all text histories."""

import hashlib
from pathlib import Path
import zipfile
import sys

root = Path(__file__).resolve().parents[1]


def build(target):
    files = {}
    for folder, names in {
        "benchmark_review": "PROTOCOL.md README.md LICENSE_AUDIT.md input_hashes.json synthetic.py synthetic_scores.json results.json rebuild.py analyze.py test_review.py package.py natural.py natural_counts.json test_natural.py domain.json domain_review.py",
        "checks_dec21": "README.md reconstruct.py downstream.json semantic.json folds.json reader_check.py test_reader.py",
        "extensions_dec20": "fetch.py transfer.py",
    }.items():
        for fname in names.split():
            p = folder + "/" + fname
            files[p] = (root / p).read_bytes()
    files["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(v).hexdigest()}  {k}\n" for k, v in sorted(files.items())
    ).encode()
    with zipfile.ZipFile(target, "x") as z:
        for k, v in sorted(files.items()):
            z.writestr(zipfile.ZipInfo(k), v, compress_type=zipfile.ZIP_DEFLATED)


if __name__ == "__main__":
    build(sys.argv[1])
