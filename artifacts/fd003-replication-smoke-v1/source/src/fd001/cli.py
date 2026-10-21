import argparse
import json
from pathlib import Path
from .data import project_root
from .experiments import run_development


def main():
    parser = argparse.ArgumentParser(description="FD001 reproducible research commands")
    parser.add_argument("stage", choices=["temporal", "neural", "reliability", "freeze", "test"])
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--temporal", type=Path)
    parser.add_argument("--neural", type=Path)
    parser.add_argument("--procedure", type=Path)
    args = parser.parse_args()
    root = project_root()
    config = json.loads((args.config or root / "configs/development.json").read_text())
    if args.stage in {"temporal", "neural"}:
        run_development(root, args.out, config, args.stage)
    else:
        from .final_procedure import run_reliability, freeze, evaluate_test
        if args.stage == "reliability":
            if args.temporal is None or args.neural is None: parser.error("reliability requires --temporal and --neural")
            run_reliability(root, args.out, config, args.temporal, args.neural)
        elif args.stage == "freeze":
            if args.procedure is None: parser.error("freeze requires --procedure")
            freeze(root, args.procedure, args.out)
        else:
            if args.procedure is None: parser.error("test requires --procedure (frozen directory)")
            evaluate_test(root, args.procedure, args.out)


if __name__ == "__main__":
    main()

