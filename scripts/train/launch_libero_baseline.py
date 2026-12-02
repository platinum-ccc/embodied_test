#!/usr/bin/env python3
"""Compatibility launcher for unmodified LIBERO 0.1 baseline code.

LIBERO's Sequential algorithm hard-codes persistent_workers=True. PyTorch
forbids that when num_workers=0, which is required for LIBERO's h5py dataset
under its forced spawn multiprocessing mode. This patches only the imported
DataLoader reference at process startup; no upstream source file is changed.

The upstream Sequential implementation restores the best *evaluated* state
after every task. With ``n_epochs < eval_every``, that can be the epoch-0
state, despite gradient updates having occurred. We additionally save a
``task<N>_model_last.pth`` snapshot immediately after the final update and
before that restoration. The upstream ``task<N>_model.pth`` remains its
official best-by-success checkpoint.
"""
from __future__ import annotations

import inspect
import multiprocessing
import textwrap

from torch.utils.data import DataLoader as TorchDataLoader

import libero.lifelong.algos.base as libero_base


def compatible_dataloader(*args, **kwargs):
    if kwargs.get("num_workers", 0) == 0:
        kwargs["persistent_workers"] = False
    return TorchDataLoader(*args, **kwargs)


libero_base.DataLoader = compatible_dataloader


def add_last_checkpoint_snapshot() -> None:
    """Patch exactly one upstream method in memory, with layout checks."""
    original = inspect.getsource(libero_base.Sequential.learn_one_task)
    # inspect returns a class-indented method. Dedent before both matching and
    # replacing; otherwise an eight-space marker is searched in four-space text
    # and the patch silently does nothing.
    patched = textwrap.dedent(original)
    marker = "    # load the best performance agent on the current task\n"
    if patched.count(marker) != 1:
        raise SystemExit(
            "Unsupported LIBERO base.py layout: cannot locate the final-state "
            "checkpoint insertion point."
        )
    snapshot = (
        "    # Preserve the weights after the final gradient-update epoch.\n"
        "    # The following upstream line may restore an earlier best-eval state.\n"
        "    final_checkpoint_name = os.path.join(\n"
        "        self.experiment_dir, f\"task{task_id}_model_last.pth\"\n"
        "    )\n"
        "    torch_save_model(self.policy, final_checkpoint_name, cfg=self.cfg)\n"
        "    print(f\"[project] saved final-update checkpoint: {final_checkpoint_name}\", flush=True)\n\n"
    )
    patched = patched.replace(marker, snapshot + marker, 1)
    if "saved final-update checkpoint" not in patched:
        raise SystemExit("Failed to apply the final-state checkpoint patch.")
    namespace: dict[str, object] = {}
    exec(compile(patched, "<libero-last-checkpoint-patch>", "exec"), libero_base.__dict__, namespace)
    libero_base.Sequential.learn_one_task = namespace["learn_one_task"]


add_last_checkpoint_snapshot()

from libero.lifelong.main import main  # noqa: E402


if __name__ == "__main__":
    if multiprocessing.get_start_method(allow_none=True) != "spawn":
        multiprocessing.set_start_method("spawn", force=True)
    main()
