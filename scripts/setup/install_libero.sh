#!/usr/bin/env bash
set -euo pipefail

# Run from repository root after: conda env create -f environment.yml && conda activate libero-lab
# This script only writes inside this repository and the active Conda environment.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
LIBERO_DIR="$ROOT/third_party/LIBERO"
REPO_URL="https://github.com/Lifelong-Robot-Learning/LIBERO.git"

if [[ "${CONDA_DEFAULT_ENV:-}" != "libero-lab" ]]; then
  echo "ERROR: activate the libero-lab Conda environment before continuing." >&2
  exit 2
fi
mkdir -p "$ROOT/third_party" "$ROOT/data/libero" "$ROOT/checkpoints" "$ROOT/logs" "$ROOT/outputs"
if [[ -e "$LIBERO_DIR" ]]; then
  echo "ERROR: $LIBERO_DIR already exists; refusing to overwrite it." >&2
  echo "Inspect it, then choose a different path or remove it yourself if appropriate." >&2
  exit 3
fi
git clone "$REPO_URL" "$LIBERO_DIR"
python -m pip install --upgrade pip
python -m pip install -r "$ROOT/requirements.txt"
# compat mode installs a source-root .pth entry. This supports LIBERO revisions
# whose outer libero/ directory is a namespace package (no __init__.py).
python -m pip install -e "$LIBERO_DIR" --config-settings editable_mode=compat
python "$ROOT/scripts/setup/configure_libero_paths.py" --root "$ROOT"
echo "Installed LIBERO at $LIBERO_DIR"
echo "Next: bash scripts/setup/check_env.sh"
