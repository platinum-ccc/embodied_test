#!/usr/bin/env python3
"""LOCAL-ONLY: create a Transformers 4.21-compatible BERT cache for offline LIBERO."""
from __future__ import annotations
import argparse
from pathlib import Path

MODEL = "bert-base-cased"
EXPECTED_TRANSFORMERS = "4.21.1"

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="assets/hf/bert-base-cased-transformers-4.21.1")
    args = parser.parse_args()
    target = Path(args.output_dir).resolve()
    if target.exists() and any(target.iterdir()):
        raise SystemExit(f"Refusing to overwrite non-empty cache: {target}")
    try:
        import transformers
        from transformers import AutoModel, AutoTokenizer
    except ImportError as exc:
        raise SystemExit("Install transformers==4.21.1 and torch in this local environment first.") from exc
    if transformers.__version__ != EXPECTED_TRANSFORMERS:
        raise SystemExit(f"Expected transformers=={EXPECTED_TRANSFORMERS}, found {transformers.__version__}.")
    target.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {MODEL} into legacy cache: {target}")
    AutoTokenizer.from_pretrained(MODEL, cache_dir=str(target))
    AutoModel.from_pretrained(MODEL, cache_dir=str(target))
    # Verify that the exact same library version can load without a network.
    AutoTokenizer.from_pretrained(MODEL, cache_dir=str(target), local_files_only=True)
    AutoModel.from_pretrained(MODEL, cache_dir=str(target), local_files_only=True)
    print("Offline BERT cache verification: PASS")

if __name__ == "__main__":
    main()
