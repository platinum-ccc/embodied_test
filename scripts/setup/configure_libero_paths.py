"""Create LIBERO's project-scoped path config, never ~/.libero."""
import argparse
from pathlib import Path
import yaml

parser = argparse.ArgumentParser()
parser.add_argument("--root", required=True)
args = parser.parse_args()
root = Path(args.root).resolve()
libero = root / "third_party" / "LIBERO" / "libero" / "libero"
values = {"benchmark_root": str(libero), "bddl_files": str(libero / "bddl_files"),
          "init_states": str(libero / "init_files"), "datasets": str(root / "data" / "libero"),
          "assets": str(libero / "assets")}
output = root / ".runtime" / "libero" / "config.yaml"
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(yaml.safe_dump(values, sort_keys=False), encoding="utf-8")
print(f"Wrote {output}")
