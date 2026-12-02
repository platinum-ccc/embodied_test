from __future__ import annotations
import csv, logging
from pathlib import Path
def make_logger(run_dir: Path) -> logging.Logger:
    logger = logging.getLogger(str(run_dir)); logger.setLevel(logging.INFO); logger.handlers.clear()
    handler = logging.FileHandler(run_dir / 'train.log', encoding='utf-8')
    handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
    logger.addHandler(handler); logger.addHandler(logging.StreamHandler()); return logger
def write_metrics(path: Path, metrics: dict) -> None:
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics)); writer.writeheader(); writer.writerow(metrics)
