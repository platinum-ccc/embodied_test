#!/usr/bin/env bash
set -euo pipefail
# Run from repository root after LIBERO installation. This does not overwrite an existing dataset.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TARGET="$ROOT/data/libero/libero_spatial"
if [[ -e "$TARGET" ]]; then
  echo "ERROR: $TARGET already exists; refusing to overwrite downloaded data." >&2
  exit 3
fi
mkdir -p "$ROOT/data/libero"
export LIBERO_CONFIG_PATH="$ROOT/.runtime/libero"
export PYTHONPATH="$ROOT/third_party/LIBERO:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
cd "$ROOT/third_party/LIBERO"
python benchmark_scripts/download_libero_datasets.py --datasets libero_spatial --download-dir "$ROOT/data/libero" --use-huggingface
if [[ ! -d "$TARGET" ]]; then
  echo "ERROR: expected official data at $TARGET but it was not found. Do not move files; send this output back." >&2
  exit 4
fi
date -Iseconds > "$ROOT/data/libero/libero_spatial.download_date.txt"
echo "Dataset available through $TARGET"
