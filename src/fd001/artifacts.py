from pathlib import Path
from datetime import datetime, timezone
import hashlib
import importlib.metadata as metadata
import json
import platform
import subprocess
import numpy as np


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    def convert(v):
        if isinstance(v, np.ndarray): return v.tolist()
        if isinstance(v, np.generic): return v.item()
        if isinstance(v, Path): return str(v)
        raise TypeError(type(v).__name__)
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False, default=convert) + "\n")


def environment():
    names = ["numpy", "pandas", "scipy", "scikit-learn", "torch", "matplotlib", "joblib", "threadpoolctl"]
    return {"python": platform.python_version(), "platform": platform.platform(),
            "packages": {n: metadata.version(n) for n in names}, "device": "cpu", "threads": 4}


def start_run(root, out, config):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "config.json", config)
    sources = {str(p.relative_to(root)): sha256(p) for p in sorted((root / "src/fd001").glob("*.py"))}
    write_json(out / "manifest.json", {"status": "running", "started_utc": datetime.now(timezone.utc).isoformat(),
        "environment": environment(), "training_sha256": sha256(root / "data/raw/cmapss_data/train_FD001.txt"),
        "code_sha256": sources, "config_sha256": sha256(out / "config.json"),
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
        "official_test_read": False})
    return out


def finish_run(out, elapsed, **extra):
    path = Path(out) / "manifest.json"
    record = json.loads(path.read_text())
    record.update(status="complete", elapsed_seconds=elapsed, completed_utc=datetime.now(timezone.utc).isoformat(), **extra)
    record["artifacts_sha256"] = {str(p.relative_to(out)): sha256(p) for p in sorted(Path(out).rglob("*"))
                                if p.is_file() and p != path}
    write_json(path, record)
