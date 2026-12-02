#!/usr/bin/env python3
"""Reproducible launcher for the upstream LIBERO baseline; no upstream source is modified."""
from __future__ import annotations
import argparse, os, platform, shutil, subprocess, sys
from datetime import datetime
from pathlib import Path
from src.utils.config import ROOT, dump_yaml, resolved_experiment
from src.utils.logger import make_logger, write_metrics

def metadata(run: Path, cfg: dict) -> None:
    lines = [f'python={platform.python_version()}']
    try:
        import torch
        lines += [f'torch={torch.__version__}', f'torch_cuda={torch.version.cuda}', f'cuda_available={torch.cuda.is_available()}']
        if torch.cuda.is_available(): lines.append(f'gpu={torch.cuda.get_device_name(0)}')
    except Exception as e: lines.append(f'torch_error={e!r}')
    (run/'environment_info.txt').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    for name, directory in [('git_commit.txt', ROOT), ('libero_commit.txt', ROOT/'third_party/LIBERO')]:
        try: value=subprocess.check_output(['git','rev-parse','HEAD'], cwd=directory, text=True, stderr=subprocess.DEVNULL).strip()
        except Exception: value='unavailable'
        (run/name).write_text(value+'\n', encoding='utf-8')

def main() -> None:
    ap=argparse.ArgumentParser(); ap.add_argument('--config', required=True); ap.add_argument('--run-name'); args=ap.parse_args()
    cfg=resolved_experiment(args.config); exp=cfg['experiment']; train=cfg['train']; model=cfg['model']; ds=cfg['dataset']
    stamp=datetime.now().strftime('%Y-%m-%d_%H-%M'); name=args.run_name or f"{stamp}_{exp['name']}_seed{train['seed']}"
    run=ROOT/exp['output_root']/name
    if run.exists(): raise SystemExit(f'Refusing to overwrite existing run: {run}')
    run.mkdir(parents=True); (run/'videos').mkdir(); dump_yaml(cfg, run/'config.yaml'); metadata(run,cfg)
    logger=make_logger(run); logger.info('Starting official LIBERO baseline run %s', name)
    libero=ROOT/cfg['libero']['source_dir']; data=(ROOT/cfg['libero']['dataset_root']).resolve()
    bert_cache=(ROOT/cfg['libero']['bert_cache_dir']).resolve()
    if not bert_cache.is_dir(): raise SystemExit(f"Offline BERT cache missing: {bert_cache}. See docs/environment_setup.md.")
    try:
        from transformers import AutoModel, AutoTokenizer
        AutoTokenizer.from_pretrained('bert-base-cased', cache_dir=str(bert_cache), local_files_only=True)
        AutoModel.from_pretrained('bert-base-cased', cache_dir=str(bert_cache), local_files_only=True)
    except Exception as exc:
        raise SystemExit(f"Offline BERT cache is incomplete or incompatible: {exc!r}") from exc
    # Upstream passes cache_dir=./bert. A run-local symlink preserves its source unchanged.
    (run/'bert').symlink_to(bert_cache, target_is_directory=True)
    env=os.environ.copy(); env.update({'LIBERO_CONFIG_PATH':str(ROOT/'.runtime/libero'), 'MUJOCO_GL':cfg['env']['mujoco_gl'], 'MUJOCO_EGL_DEVICE_ID':str(train['gpu_id']), 'CUDA_VISIBLE_DEVICES':str(train['gpu_id']), 'PYTHONPATH':str(libero)+os.pathsep+str(ROOT)+os.pathsep+env.get('PYTHONPATH',''), 'TRANSFORMERS_OFFLINE':'1', 'HF_HUB_OFFLINE':'1'})
    # Upstream LIBERO owns its experiment-dir convention. Execute it in our
    # run directory so its ./experiments tree remains a run artifact.
    command=[sys.executable, str(ROOT/'scripts/train/launch_libero_baseline.py'), f"seed={train['seed']}", f"benchmark_name={exp['benchmark']}", f"policy={model['name']}", f"lifelong={model['algorithm']}", f"device=cuda:0", f"folder={data}", f"train.n_epochs={train['epochs']}", f"train.batch_size={train['batch_size']}", f"train.num_workers={train['num_workers']}", f"train.optimizer.kwargs.lr={train['learning_rate']}", f"eval.eval={str(train['evaluate_during_training']).lower()}", f"eval.eval_every={train['eval_every']}", f"eval.n_eval={train['official_eval_episodes']}", f"use_wandb={str(cfg['libero']['use_wandb']).lower()}", "hydra.run.dir=."]
    logger.info('Command: %s', ' '.join(map(str,command)))
    with (run/'train.log').open('a', encoding='utf-8') as log:
        result=subprocess.run(command, cwd=run, env=env, stdout=log, stderr=subprocess.STDOUT, text=True)
    write_metrics(run/'metrics.csv', {'returncode':result.returncode, 'official_run_dir':str(run/'experiments')})
    if result.returncode:
        raise SystemExit(f'LIBERO failed ({result.returncode}); send {run}/train.log')
    final_candidates=sorted((run/'experiments').rglob('task*_model_last.pth'), key=lambda p:p.stat().st_mtime) if (run/'experiments').exists() else []
    best_candidates=sorted((run/'experiments').rglob('task*_model.pth'), key=lambda p:p.stat().st_mtime) if (run/'experiments').exists() else []
    if not best_candidates:
        raise SystemExit('LIBERO finished but no official task*_model.pth was produced; send train.log.')
    checkpoint_dir = ROOT/exp['checkpoint_root']/name
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    # Preserve the official best model even when a project compatibility patch
    # fails to emit the final-update snapshot.
    shutil.copy2(best_candidates[-1], run/'checkpoint_best.pt')
    shutil.copy2(best_candidates[-1], checkpoint_dir/'checkpoint_best.pt')
    if not final_candidates:
        raise SystemExit('LIBERO finished and checkpoint_best.pt was saved, but no task*_model_last.pth was produced; send train.log.')
    shutil.copy2(final_candidates[-1], run/'checkpoint_last.pt')
    shutil.copy2(final_candidates[-1], checkpoint_dir/'checkpoint_last.pt')
    print(f'Success. Run directory: {run}')
if __name__ == '__main__': main()
