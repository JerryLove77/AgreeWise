"""Download the PrivacyQA dataset (Ravichander et al., EMNLP 2019) and verify it.

Source: https://github.com/AbhilashaRavichander/PrivacyQA_EMNLP (MIT license).
Files are fetched from a fixed upstream commit, not from the moving master branch, and each
file's SHA-256 checksum is verified, so every run of this project uses the same bytes.
(The pinned commit is also the latest one on master, unchanged since April 2020.)
Files are saved to data/raw/privacyqa/, which is git-ignored, so the raw data is never
committed to our repository.

Usage:
    python scripts/download_privacyqa.py            # fetch missing files; re-fetch any that fail the check
    python scripts/download_privacyqa.py --force    # re-download everything
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

COMMIT = "5178ff3eaf61cbdaea03d85ff23b676b3fea451f"
BASE_URL = f"https://raw.githubusercontent.com/AbhilashaRavichander/PrivacyQA_EMNLP/{COMMIT}/data/"

# local file name -> (path inside the upstream data/ folder, SHA-256 of the file at COMMIT)
FILES = {
    "policy_train_data.csv": (
        "policy_train_data.csv",
        "81aa674452fc822a49d7d96aead91fc85199ec99b6a56c7a862bb9deb02f004a",
    ),
    "policy_test_data.csv": (
        "policy_test_data.csv",
        "3822409246bfc733cdb17bb7bea85a92d906d76dae48763350c3306ee24a924a",
    ),
    "train_opp_annotations.csv": (
        "meta-annotations/OPP-115%20Annotations/train_opp_annotations.csv",
        "f8a8c9071a92390a17efa5b49d26575395f90e293df640ebba439534747bf2df",
    ),
    "test_opp_annotations.csv": (
        "meta-annotations/OPP-115%20Annotations/test_opp_annotations.csv",
        "4f667d200cd0141c8ac7d265b96eba27b7195d2cb869e4e8b6760b1f5f4b55de",
    ),
}

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = PROJECT_ROOT / "data" / "raw" / "privacyqa"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(out_dir: Path, force: bool = False) -> list[str]:
    """Fetch and verify every file; returns the names of files that could not be downloaded or
    failed the checksum."""
    out_dir.mkdir(parents=True, exist_ok=True)
    failed = []
    for name, (remote, expected) in FILES.items():
        dest = out_dir / name
        if dest.exists() and not force:
            if sha256(dest) == expected:
                print(f"ok    {name} (already downloaded, checksum verified)")
                continue
            print(f"redo  {name}: the existing file does not match the pinned checksum")
        tmp = dest.with_name(dest.name + ".part")
        print(f"get   {name} ...", flush=True)
        try:
            urllib.request.urlretrieve(BASE_URL + remote, tmp)
        except OSError as error:  # urllib.error.URLError is an OSError: no connection, HTTP error, ...
            if tmp.exists():
                tmp.unlink()
            print(f"FAIL  {name}: could not download it ({getattr(error, 'reason', error)})", file=sys.stderr)
            failed.append(name)
            continue
        actual = sha256(tmp)
        if actual != expected:
            tmp.unlink()
            print(f"FAIL  {name}: checksum {actual}, expected {expected}", file=sys.stderr)
            failed.append(name)
            continue
        tmp.replace(dest)
        print(f"ok    {name}: {dest.stat().st_size / 1e6:.1f} MB, checksum verified")
    return failed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output directory")
    parser.add_argument("--force", action="store_true", help="re-download files that already exist")
    args = parser.parse_args(argv)
    failed = download(args.out, args.force)
    if failed:
        print(f"{len(failed)} file(s) missing or not verified: {', '.join(failed)}. Check the internet "
              "connection and run this script again.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
