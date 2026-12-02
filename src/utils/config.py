from __future__ import annotations
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[2]
def load_yaml(path: str | Path) -> dict:
    path = Path(path)
    if not path.is_absolute(): path = ROOT / path
    return yaml.safe_load(path.read_text(encoding='utf-8')) or {}
def resolved_experiment(path: str | Path) -> dict:
    cfg = load_yaml(path)
    for key in ('env', 'dataset', 'model', 'train', 'eval'):
        cfg[key] = load_yaml(cfg[key]) if isinstance(cfg.get(key), str) else cfg.get(key, {})
    return cfg
def dump_yaml(value: dict, path: Path) -> None:
    path.write_text(yaml.safe_dump(value, sort_keys=False, allow_unicode=True), encoding='utf-8')
