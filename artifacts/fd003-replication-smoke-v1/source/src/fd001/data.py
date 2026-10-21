"""Read measured inputs separately from retrospective labels."""
from pathlib import Path
import os
import numpy as np
import pandas as pd

MEASUREMENTS = [f"setting_{i}" for i in range(1, 4)] + [f"sensor_{i}" for i in range(1, 22)]
COLUMNS = ["engine_id", "cycle"] + MEASUREMENTS


def project_root() -> Path:
    override = os.environ.get("PREDICTIVE_MAINTENANCE_ROOT")
    if override:
        return Path(override).expanduser().resolve()
    for p in [Path.cwd(), *Path.cwd().parents, Path(__file__).resolve().parents[2]]:
        if (p / "configs/development.json").is_file():
            return p
    raise FileNotFoundError("Run inside the repository or set PREDICTIVE_MAINTENANCE_ROOT.")


def validate_measurements(frame: pd.DataFrame) -> None:
    if not set(COLUMNS).issubset(frame.columns) or frame.empty:
        raise ValueError("Expected nonempty FD001 measurements with all 26 columns.")
    a = frame[COLUMNS].to_numpy(dtype=float)
    if not np.isfinite(a).all():
        raise ValueError("Measurements must be finite.")
    if frame.duplicated(["engine_id", "cycle"]).any():
        raise ValueError("Duplicate engine/cycle key.")
    for name in ["engine_id", "cycle"]:
        v = frame[name].to_numpy()
        if not ((v >= 1) & (v == np.floor(v))).all():
            raise ValueError(f"Invalid {name}.")
    for eid, group in frame.groupby("engine_id", sort=True):
        if not np.array_equal(group.cycle, np.arange(1, len(group) + 1)):
            raise ValueError(f"Engine {eid}: cycles must start at 1 and be consecutive and sorted.")


def load_measurements(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, sep=r"\s+", header=None)
    if frame.shape[1] != 26:
        raise ValueError(f"Expected 26 columns, got {frame.shape[1]}.")
    frame.columns = COLUMNS
    validate_measurements(frame)
    frame[["engine_id", "cycle"]] = frame[["engine_id", "cycle"]].astype(np.int32)
    return frame


def load_training(root: Path | None = None) -> pd.DataFrame:
    root = root or project_root()
    frame = load_measurements(root / "data/raw/cmapss_data/train_FD001.txt")
    if len(frame) != 20631 or not np.array_equal(np.sort(frame.engine_id.unique()), np.arange(1, 101)):
        raise ValueError("This experiment requires the original FD001 100-engine training fleet.")
    frame["actual_rul"] = (frame.groupby("engine_id").cycle.transform("max") - frame.cycle).astype(np.float32)
    return frame


def select_engines(frame: pd.DataFrame, ids) -> pd.DataFrame:
    subset = frame.loc[frame.engine_id.isin(ids)].copy()
    if not np.array_equal(np.sort(subset.engine_id.unique()), np.sort(ids)):
        raise ValueError("Requested engine IDs do not match selected rows.")
    return subset

