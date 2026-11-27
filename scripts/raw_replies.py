"""Archive the Qwen3 runs' raw replies on Zenodo, and fetch them back.

    python scripts/raw_replies.py fetch   # download into results/qwen3-*/, checking SHA-256
    python scripts/raw_replies.py pack    # (maintainers) write zenodo_upload/ for a new version

The six Qwen3 runs' responses.jsonl and transcripts.jsonl are too large to commit
(~320 MB), so they live in one Zenodo record, gzipped, as <run>.<file>.gz. After `fetch`,
`python scripts/reproduce.py analysis` rebuilds the -direct arms and spend_vs_price.png too.

SHA256 below is the checksum of each *uncompressed* file, so `fetch` proves it restored
exactly the bytes the analysis was run on. `pack` refuses to run if a local file no longer
matches, since a new upload must then be a new Zenodo version with new checksums.
"""
from __future__ import annotations

import gzip
import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UPLOAD = ROOT / "zenodo_upload"

# Set once the Zenodo record is published: the number in https://zenodo.org/records/<id>.
ZENODO_RECORD: str | None = "24597711"  # DOI 10.5281/zenodo.24597711

RUNS = [f"qwen3-{size}-{mode}" for mode in ("think", "direct") for size in ("4b", "8b", "14b")]
FILES = ["responses.jsonl", "transcripts.jsonl"]
# "<run>/<file>": SHA-256 of the uncompressed file, as printed by `pack`.
SHA256: dict[str, str] = {
    "qwen3-4b-think/responses.jsonl": "ea967ba3b2e5a4b387545d6c1bda419657b9434b53d83021f098718ad64a1e8b",
    "qwen3-4b-think/transcripts.jsonl": "54bf20f5bceabe0cc0a65791589ae59bda064d8baa2f1eab79c72fae1b49c545",
    "qwen3-8b-think/responses.jsonl": "54c8094b7c8a68b3d3eaf120487d3cb569843c623e01cfc6ea364e9523d0c635",
    "qwen3-8b-think/transcripts.jsonl": "bbb752682570e3602c2d5813d8deb7ba400100110dff388eec7895f74e17b939",
    "qwen3-14b-think/responses.jsonl": "2ba10bc2ec0a20c953323af65d6434fcb9771577355f6fab208a0b7cbe62cec7",
    "qwen3-14b-think/transcripts.jsonl": "4dd5c62ea59b3e615783c6580c9243cfce23a14f15ee354b113ce7feb9797f82",
    "qwen3-4b-direct/responses.jsonl": "3877f2a99eee1781e7ce603562539dd7b548b673827b23e08525ae54153d3337",
    "qwen3-4b-direct/transcripts.jsonl": "bbe1ca7a80b71d140e2f1580adbc975651adf3b40cba75b7883993f32dfc25e0",
    "qwen3-8b-direct/responses.jsonl": "6b52e319e49df91a5244fe550ade7b9a2b02b0e27a9cd1f00e1e8cf9bd492a12",
    "qwen3-8b-direct/transcripts.jsonl": "1e7353a5134dfe2399578d90c3bf6c44ff4528cdfd2ee532b6749224246b7011",
    "qwen3-14b-direct/responses.jsonl": "ddc9f9a538178b027294df73795a423a62ab3575750593552b3b112c8a48425f",
    "qwen3-14b-direct/transcripts.jsonl": "40ac9c372064380797c2dc66c44565b2951db29edd16b37aacd0c4e47627a3f6",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def pack() -> None:
    UPLOAD.mkdir(exist_ok=True)
    sums = {}
    for run in RUNS:
        for name in FILES:
            src = ROOT / "results" / run / name
            key = f"{run}/{name}"
            digest = sha256(src)
            if SHA256 and SHA256.get(key) != digest:
                sys.exit(f"{key} no longer matches the archived checksum; "
                         "publish a new Zenodo version and update SHA256.")
            sums[key] = digest
            with open(src, "rb") as fin, gzip.open(UPLOAD / f"{run}.{name}.gz", "wb", 9) as fout:
                shutil.copyfileobj(fin, fout)
            print(f"packed {key}")
    (UPLOAD / "SHA256SUMS.txt").write_text(
        "".join(f"{d}  {k}\n" for k, d in sums.items()))
    print(f"\nwrote {UPLOAD.relative_to(ROOT)}/; checksums of the uncompressed files:")
    for k, d in sums.items():
        print(f'    "{k}": "{d}",')


def fetch() -> None:
    if not ZENODO_RECORD:
        sys.exit("ZENODO_RECORD is not set yet: the raw replies have not been published.")
    for run in RUNS:
        for name in FILES:
            key, dst = f"{run}/{name}", ROOT / "results" / run / name
            if dst.exists() and sha256(dst) == SHA256[key]:
                print(f"have {key}")
                continue
            url = f"https://zenodo.org/records/{ZENODO_RECORD}/files/{run}.{name}.gz?download=1"
            tmp = dst.with_suffix(".part")
            with urllib.request.urlopen(url) as resp, gzip.open(resp) as gz, open(tmp, "wb") as f:
                shutil.copyfileobj(gz, f)
            if sha256(tmp) != SHA256[key]:
                tmp.unlink()
                sys.exit(f"{key}: checksum mismatch after download")
            tmp.replace(dst)
            print(f"fetched {key}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "pack":
        pack()
    elif cmd == "fetch":
        fetch()
    else:
        sys.exit(__doc__)
