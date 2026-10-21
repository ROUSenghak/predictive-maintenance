"""Run the fixed FD003 replication in a new output directory."""
import argparse
import json
from pathlib import Path
from fd001.data import project_root
from fd001.replication import run


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/fd003_replication.json")
    parser.add_argument("--out", required=True)
    parser.add_argument("--diagnostic", action="store_true", help="10 engines, 2 folds, 5 iterations; no research conclusion")
    args = parser.parse_args()
    root = project_root()
    path = Path(args.config)
    config = json.loads((path if path.is_absolute() else root / path).read_text())
    destination = Path(args.out)
    run(root, destination if destination.is_absolute() else root / destination, config, args.diagnostic)
