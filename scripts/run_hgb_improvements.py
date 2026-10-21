"""Run the fixed development experiment into a new, never-overwritten directory."""
import argparse
import json
from pathlib import Path
from fd001.data import project_root
from fd001.improvements import run

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/hgb_improvements.json")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    root = project_root()
    config_path = Path(args.config)
    config = json.loads((config_path if config_path.is_absolute() else root / config_path).read_text())
    out = Path(args.out)
    run(root, out if out.is_absolute() else root / out, config)
