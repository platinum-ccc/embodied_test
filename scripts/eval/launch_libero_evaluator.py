#!/usr/bin/env python3
"""Run the upstream evaluator with a project-configurable EGL context count.

Official LIBERO hard-codes ``env_num = 20`` in its standalone evaluator. On
shared headless GPUs that can exhaust EGL contexts (EGL_BAD_ALLOC). This loader
patches that single runtime line in memory; upstream files remain unchanged.
"""
from __future__ import annotations

import os
from pathlib import Path

from libero.libero.envs import DummyVectorEnv

upstream = Path(os.environ["LIBERO_EVALUATE_SCRIPT"]).resolve()
parallel_envs = int(os.environ["LIBERO_EVAL_NUM_ENVS"])
if parallel_envs < 1:
    raise SystemExit("LIBERO_EVAL_NUM_ENVS must be at least 1.")
source = upstream.read_text(encoding="utf-8")
seed_offset = int(os.environ.get("LIBERO_EVAL_SEED_OFFSET", "0"))
needle = "        env_num = 20"
if source.count(needle) != 1:
    raise SystemExit(f"Unsupported LIBERO evaluator layout: expected one {needle!r} in {upstream}.")
source = source.replace(needle, f"        env_num = {parallel_envs}", 1)
# Keep --seed unchanged because it locates the experiment directory; change only
# the simulator RNG for independent batches of rollouts. Different LIBERO
# commits place this call differently, so support both known layouts.
seed_needle = "    control_seed(args.seed)"
if source.count(seed_needle) == 1:
    source = source.replace(seed_needle, f"    control_seed(args.seed + {seed_offset})", 1)
else:
    parse_needle = "def main():\n    args = parse_args()"
    if source.count(parse_needle) != 1:
        raise SystemExit(
            f"Unsupported LIBERO evaluator layout: cannot inject rollout seed in {upstream}."
        )
    source = source.replace(
        parse_needle,
        f"def main():\n    args = parse_args()\n    control_seed(args.seed + {seed_offset})",
        1,
    )
if parallel_envs == 1:
    # The official evaluator always uses a subprocess, even for one environment.
    # EGL works in the parent smoke-test process but can fail in that child process.
    vector_needle = "        env = SubprocVectorEnv("
    if source.count(vector_needle) != 1:
        raise SystemExit(f"Unsupported LIBERO evaluator layout: expected one {vector_needle!r} in {upstream}.")
    source = source.replace(vector_needle, "        env = DummyVectorEnv(", 1)
globals_dict = {"__name__": "__main__", "__file__": str(upstream), "DummyVectorEnv": DummyVectorEnv}
exec(compile(source, str(upstream), "exec"), globals_dict)
