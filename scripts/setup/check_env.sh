#!/usr/bin/env bash
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# Some LIBERO revisions expose the outer `libero/` as a namespace package.
# Keep this source-root path explicit; do not modify upstream source files.
export PYTHONPATH="$ROOT/third_party/LIBERO:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export LIBERO_CONFIG_PATH="$ROOT/.runtime/libero"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export MUJOCO_EGL_DEVICE_ID="${MUJOCO_EGL_DEVICE_ID:-0}"
echo "Repository: $ROOT"
echo "MUJOCO_GL=$MUJOCO_GL  MUJOCO_EGL_DEVICE_ID=$MUJOCO_EGL_DEVICE_ID"
python - <<'PY'
import os, platform
print('Python:', platform.python_version())
try:
 import torch
 print('torch:', torch.__version__, 'CUDA build:', torch.version.cuda)
 print('CUDA available:', torch.cuda.is_available(), 'count:', torch.cuda.device_count())
 if torch.cuda.is_available(): print('GPU 0:', torch.cuda.get_device_name(0))
except Exception as e: print('TORCH FAILED:', repr(e))
for module in ('mujoco','robosuite','robomimic','libero'):
 try:
  m=__import__(module); print(f'{module}: OK ({getattr(m, "__version__", "version not exposed")})')
 except Exception as e: print(f'{module}: FAILED: {e!r}')
PY
if command -v nvidia-smi >/dev/null; then nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader; fi
if command -v ffmpeg >/dev/null; then ffmpeg -version 2>&1 | head -n 1; else echo 'ffmpeg: NOT FOUND'; fi
python - <<'PY'
import os
try:
 from libero.libero import benchmark
 from libero.libero.envs import OffScreenRenderEnv
 from libero.libero import get_libero_path
 suite=benchmark.get_benchmark_dict()['libero_spatial'](); task=suite.get_task(0)
 path=os.path.join(get_libero_path('bddl_files'), task.problem_folder, task.bddl_file)
 env=OffScreenRenderEnv(bddl_file_name=path, camera_heights=128, camera_widths=128)
 env.reset(); env.close(); print('LIBERO EGL smoke test: PASS')
except Exception as e:
 print('LIBERO EGL smoke test: FAILED:', repr(e)); raise
PY
