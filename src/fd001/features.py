"""Causal endpoint windows and chronological summary representations."""
import numpy as np
import pandas as pd
from .data import validate_measurements

REPRESENTATIONS = ("latest", "mean_only", "latest_mean", "latest_mean_std", "latest_mean_slope",
                   "summary", "mean_slope", "flattened")
BLOCKS = {"latest": ("latest",), "mean_only": ("mean",), "latest_mean": ("latest", "mean"),
          "latest_mean_std": ("latest", "mean", "std"), "latest_mean_slope": ("latest", "mean", "slope"),
          "summary": ("latest", "mean", "std", "slope"), "mean_slope": ("mean", "slope")}


def make_windows(frame, prep, length=30, endpoints_only=False):
    validate_measurements(frame)
    xs, records = [], []
    for eid, group in frame.groupby("engine_id", sort=True):
        values = prep.transform(group)
        if endpoints_only:
            ends = [len(group) - 1]
        else:
            ends = range(length - 1, len(group))
        for end in ends:
            window = values[max(0, end - length + 1):end + 1]
            padded = length - len(window)
            if padded:
                window = np.concatenate([np.repeat(window[:1], padded, axis=0), window])
            xs.append(window)
            rec = {"engine_id": int(eid), "end_cycle": int(group.cycle.iloc[end]), "padded_cycles": padded}
            if "actual_rul" in group:
                rec["actual_rul"] = float(group.actual_rul.iloc[end])
            records.append(rec)
    if not xs:
        raise ValueError("No eligible windows. Need 30 observations, or endpoints_only=True for left padding.")
    keys = pd.DataFrame(records)
    if keys.duplicated(["engine_id", "end_cycle"]).any():
        raise ValueError("Window keys are not unique.")
    return np.asarray(xs, dtype=np.float32), keys


def summaries(windows):
    v = np.asarray(windows, dtype=np.float64)
    if v.ndim != 3 or v.shape[1] < 2 or not len(v) or not np.isfinite(v).all():
        raise ValueError("Expected finite nonempty (examples, time, measurements) array.")
    t = np.arange(v.shape[1], dtype=float) - (v.shape[1] - 1) / 2
    return {"latest": v[:, -1], "mean": v.mean(axis=1), "std": v.std(axis=1, ddof=0),
            "slope": np.einsum("t,ntf->nf", t, v) / (t @ t)}


def represent(windows, representation):
    if representation == "flattened":
        return np.asarray(windows, dtype=np.float64).reshape(len(windows), -1)
    s = summaries(windows)
    return np.concatenate([s[b] for b in BLOCKS[representation]], axis=1)


def feature_names(features, representation, length=30):
    if representation == "flattened":
        return [f"{c}__lag_{lag}" for lag in range(length - 1, -1, -1) for c in features]
    return [f"{c}__{stat}" for stat in BLOCKS[representation] for c in features]


def shuffle_earlier(windows, seed):
    """Match package's permutation algorithm; reuse a single temporal order across sensors.

    Each train/validation call starts its own documented RNG stream, matching the supplied
    control. This depends only on row order and seed, never labels. It is a research control.
    """
    v = np.asarray(windows, dtype=np.float64)
    order = np.argsort(np.random.default_rng(seed).random((len(v), v.shape[1] - 1)), axis=1)
    shuffled = np.concatenate([np.take_along_axis(v[:, :-1], order[:, :, None], axis=1), v[:, -1:]], axis=1)
    before, after = summaries(v), summaries(shuffled)
    if not np.array_equal(before["latest"], after["latest"]):
        raise AssertionError("Shuffle changed latest readings.")
    for stat in ["mean", "std"]:
        np.testing.assert_allclose(before[stat], after[stat], rtol=1e-12, atol=1e-12)
    return shuffled


def shuffled_summary(windows, seed):
    # Reuse the invariant blocks exactly, avoiding floating reduction-order effects on tree bins.
    original = summaries(windows)
    shuffled = summaries(shuffle_earlier(windows, seed))
    return np.concatenate([original["latest"], original["mean"], original["std"], shuffled["slope"]], axis=1)

