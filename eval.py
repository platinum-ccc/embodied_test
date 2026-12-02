#!/usr/bin/env python3
"""Evaluate a LIBERO checkpoint and aggregate reproducible rollout batches."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from math import ceil
from pathlib import Path

from src.utils.config import ROOT, resolved_experiment
from src.utils.video import find_videos


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def expected_source_checkpoint(run: Path, load_task: int, checkpoint: Path) -> Path:
    """Resolve the exact upstream file whose bytes were copied by train.py."""
    names = (f"task{load_task}_model_last.pth", f"task{load_task}_model.pth")
    for name in names:
        candidates = list((run / "experiments").rglob(name))
        for candidate in sorted(candidates, key=lambda p: p.stat().st_mtime, reverse=True):
            if file_sha256(checkpoint) == file_sha256(candidate):
                return candidate
    raise SystemExit(
        f"Checkpoint does not match task {load_task}'s official-best or final-state "
        f"file under {run / 'experiments'}. Set eval.load_task correctly or use a "
        "checkpoint copied by this project."
    )


def load_stats(stats: list[Path]) -> list[dict]:
    import torch
    result = []
    for stat in stats:
        value = torch.load(stat, map_location="cpu")
        result.append({"path": str(stat), "loss": float(value["loss"]), "success_rate": float(value["success_rate"])})
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    args = ap.parse_args()
    cfg = resolved_experiment(args.config)
    ckpt = Path(args.checkpoint).resolve()
    if not ckpt.is_file():
        raise SystemExit(f"Checkpoint not found: {ckpt}")
    run = ckpt.parent.parent if ckpt.parent.name == "checkpoints" else ckpt.parent
    if not (run / "experiments").exists():
        candidate = ROOT / cfg["experiment"]["output_root"] / ckpt.parent.name
        if candidate.is_dir():
            run = candidate
    if not (run / "experiments").exists():
        raise SystemExit("Checkpoint provenance not found. Use a checkpoint from outputs/<run>/ or checkpoints/<run>/.")

    e, t, m = cfg["eval"], cfg["train"], cfg["model"]
    episodes, parallel_envs = int(e["episodes"]), int(e["parallel_envs"])
    if episodes < 1 or parallel_envs < 1:
        raise SystemExit("eval.episodes and eval.parallel_envs must both be at least 1.")
    source_ckpt = expected_source_checkpoint(run, int(e["load_task"]), ckpt)
    bert_cache = (ROOT / cfg["libero"]["bert_cache_dir"]).resolve()
    if not bert_cache.is_dir():
        raise SystemExit(f"Offline BERT cache missing: {bert_cache}. See docs/environment_setup.md.")
    try:
        from transformers import AutoModel, AutoTokenizer
        from transformers import logging as transformers_logging
        transformers_logging.set_verbosity_error()
        AutoTokenizer.from_pretrained("bert-base-cased", cache_dir=str(bert_cache), local_files_only=True)
        AutoModel.from_pretrained("bert-base-cased", cache_dir=str(bert_cache), local_files_only=True)
    except Exception as exc:
        raise SystemExit(f"Offline BERT cache is incomplete or incompatible: {exc!r}") from exc
    bert_link = run / "bert"
    if not bert_link.exists():
        bert_link.symlink_to(bert_cache, target_is_directory=True)

    libero = ROOT / cfg["libero"]["source_dir"]
    base_env = os.environ.copy()
    base_env.update({
        "LIBERO_CONFIG_PATH": str(ROOT / ".runtime/libero"),
        "MUJOCO_GL": cfg["env"]["mujoco_gl"],
        "MUJOCO_EGL_DEVICE_ID": str(t["gpu_id"]),
        "CUDA_VISIBLE_DEVICES": str(t["gpu_id"]),
        "PYTHONPATH": str(libero) + os.pathsep + str(ROOT) + os.pathsep + base_env.get("PYTHONPATH", ""),
        "TRANSFORMERS_OFFLINE": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_VERBOSITY": "error",
        "LIBERO_EVALUATE_SCRIPT": str(libero / "libero/lifelong/evaluate.py"),
    })
    batch_root, saved_root = run / "eval_batches", run / "experiments_saved"
    batch_root.mkdir(exist_ok=True)
    weighted_success, all_batches = 0.0, []
    batch_count = ceil(episodes / parallel_envs)
    with (run / "eval.log").open("w", encoding="utf-8") as log:
        for batch_index in range(batch_count):
            batch_episodes = min(parallel_envs, episodes - batch_index * parallel_envs)
            env = base_env.copy()
            env.update({"LIBERO_EVAL_NUM_ENVS": str(batch_episodes), "LIBERO_EVAL_SEED_OFFSET": str(batch_index)})
            cmd = [sys.executable, str(ROOT / "scripts/eval/launch_libero_evaluator.py"),
                   "--experiment_dir", str(run / "experiments"), "--benchmark", cfg["experiment"]["task_suite"],
                   "--task_id", str(e["task_id"]), "--algo", m["algorithm"], "--policy", m["name"],
                   "--seed", str(t["seed"]), "--load_task", str(e["load_task"]), "--device_id", "0"]
            if e["save_rollout_video"]:
                cmd.append("--save-videos")
            log.write(f"\n===== rollout batch {batch_index + 1}/{batch_count}; n={batch_episodes} =====\n")
            log.flush()
            result = subprocess.run(cmd, cwd=run, env=env, stdout=log, stderr=subprocess.STDOUT, text=True)
            if result.returncode:
                raise SystemExit(f"Evaluation batch {batch_index + 1} failed; send {run / 'eval.log'}.")
            stats = sorted(saved_root.rglob("*.stats"), key=lambda p: p.stat().st_mtime, reverse=True) if saved_root.exists() else []
            parsed = load_stats(stats[:1])
            if len(parsed) != 1:
                raise SystemExit(f"Expected one stats file for batch {batch_index + 1}, found {len(parsed)}.")
            record = parsed[0]
            record.update({"batch_index": batch_index, "episodes": batch_episodes, "seed_offset": batch_index})
            weighted_success += record["success_rate"] * batch_episodes
            all_batches.append(record)
            archive = batch_root / f"batch_{batch_index:03d}"
            archive.mkdir(exist_ok=True)
            shutil.copy2(Path(record["path"]), archive / Path(record["path"]).name)
            for video in find_videos(saved_root):
                shutil.copy2(video, archive / f"batch_{batch_index:03d}_{video.name}")

    payload = {"checkpoint": str(ckpt), "official_source_checkpoint": str(source_ckpt),
               "checkpoint_kind": "last" if source_ckpt.name.endswith("_last.pth") else "best",
               "task_id": int(e["task_id"]), "load_task": int(e["load_task"]),
               "episodes_requested": episodes, "parallel_envs": parallel_envs,
               "success_rate": weighted_success / episodes, "batches": all_batches}
    (run / "eval_results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    for video in find_videos(batch_root):
        shutil.copy2(video, run / "videos" / video.name)
    print(f"Evaluation complete: {run / 'eval_results.json'}")


if __name__ == "__main__":
    main()
