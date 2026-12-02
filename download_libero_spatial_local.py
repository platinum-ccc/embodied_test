#!/usr/bin/env python3
"""LOCAL-ONLY helper: download the official LIBERO-Spatial dataset for later upload.

This script is intentionally not used by the server workflow. It downloads only
libero_spatial from Hugging Face and never deletes or overwrites existing data.
"""
from __future__ import annotations

import argparse
import hashlib
from datetime import datetime, timezone
from pathlib import Path

REPO_ID = "yifengzhu-hf/LIBERO-datasets"
DATASET = "libero_spatial"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Download only LIBERO-Spatial locally.")
    parser.add_argument("--output-dir", default="data/libero", help="Parent directory for libero_spatial.")
    args = parser.parse_args()
    parent = Path(args.output_dir).resolve()
    target = parent / DATASET
    if target.exists():
        raise SystemExit(f"Refusing to overwrite existing directory: {target}")
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise SystemExit("Install the local-only dependency first: python -m pip install huggingface_hub") from exc

    parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading only {DATASET} from {REPO_ID} into {parent}")
    snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        local_dir=str(parent),
        allow_patterns=f"{DATASET}/*",
        local_dir_use_symlinks=False,
    )
    files = sorted(target.rglob("*.hdf5")) if target.is_dir() else []
    if len(files) != 10:
        raise SystemExit(f"Download integrity check failed: expected 10 HDF5 files, found {len(files)} in {target}")
    manifest = parent / f"{DATASET}.manifest.sha256"
    # Force Unix LF lines so a manifest produced on Windows verifies on Linux.
    with manifest.open("w", encoding="utf-8", newline="\n") as out:
        out.write(f"# source={REPO_ID}\n# downloaded_at_utc={datetime.now(timezone.utc).isoformat()}\n")
        for file in files:
            out.write(f"{sha256(file)}  {file.relative_to(parent).as_posix()}\n")
    print(f"Verified {len(files)} HDF5 files.")
    print(f"Checksum manifest: {manifest}")
    print("Next (optional): package data/libero/libero_spatial and its manifest for server upload.")


if __name__ == "__main__":
    main()
