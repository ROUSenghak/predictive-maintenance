"""Fixed FD003 history-length replication, isolated from frozen FD001 code.

Only train_FD003.txt is a model-data input. The runtime file guard rejects
official test input/label opens during the run (defense against accidental
access, not an adversarial security sandbox).
"""
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

from .artifacts import environment, finish_run, sha256, write_json
from .data import COLUMNS, load_measurements, select_engines
from .evaluation import summarize_predictions, paired_engine_bootstrap
from .features import make_windows, represent
from .preprocessing import Preprocessor
from .splitting import assert_disjoint


def utc_now():
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def forbid_official_files():
    """Reject Python-level file opens of all C-MAPSS official test files."""
    state = {"active": True}

    def guard(event, args):
        if state["active"] and event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
            name = Path(os.fsdecode(args[0])).name
            if re.fullmatch(r"(?:test|RUL)_FD\d{3}\.txt", name, flags=re.IGNORECASE):
                raise PermissionError(f"Official test access forbidden during replication: {name}")

    sys.addaudithook(guard)
    try:
        yield
    finally:
        # Audit hooks cannot be removed; inactive closures do no file inspection.
        state["active"] = False


def validate_config(config):
    expected = {
        "dataset": "FD003", "training_file": "data/raw/cmapss_data/train_FD003.txt",
        "expected_engines": 100, "history_lengths": [30, 50], "endpoint_min": 70,
        "outer_folds": 5, "outer_seed": 42, "threads": 4, "target": "uncapped_RUL",
        "clip_predictions": False, "include_age": False, "primary": "equal_engine_mae",
        "comparison": "history_50 minus history_30", "near_failure_mae_allowance_cycles": .5,
        "bootstrap_draws": 10000, "bootstrap_seed": 15042,
        "hgb": dict(loss="squared_error", max_iter=200, learning_rate=.05, max_leaf_nodes=15,
                    min_samples_leaf=20, l2_regularization=1., random_state=42, early_stopping=False),
    }
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"Fixed replication protocol mismatch: {key}")


def load_replication_training(root, config):
    validate_config(config)
    frame = load_measurements(Path(root) / config["training_file"])
    if not np.array_equal(np.sort(frame.engine_id.unique()), np.arange(1, 101)):
        raise ValueError("Expected FD003 training engine IDs 1 through 100.")
    if frame.groupby("engine_id").cycle.max().lt(config["endpoint_min"] + 30).any():
        raise ValueError("Every engine must provide all 31 near-failure endpoints after cycle 70.")
    frame["actual_rul"] = (frame.groupby("engine_id").cycle.transform("max") - frame.cycle).astype(np.float32)
    return frame


def replication_folds(ids, n_splits=5, seed=42):
    ids = np.sort(np.unique(ids))
    result = []
    for fold, (tr, va) in enumerate(KFold(n_splits, shuffle=True, random_state=seed).split(ids), 1):
        train, valid = ids[tr].tolist(), ids[va].tolist()
        assert_disjoint(train, valid)
        result.append(dict(fold=fold, train=train, valid=valid))
    return result


def feature_table(frame, preprocessor, length, endpoint_min=70):
    if length not in (30, 50) or endpoint_min < length:
        raise ValueError("Replication requires 30/50 cycles and complete matching histories.")
    windows, keys = make_windows(frame, preprocessor, length=length)
    keep = keys.end_cycle.ge(endpoint_min).to_numpy()
    return represent(windows[keep], "mean_slope"), keys.loc[keep].reset_index(drop=True)


@dataclass
class ReplicationPredictor:
    preprocessor: Preprocessor
    estimator: HistGradientBoostingRegressor
    length: int

    def predict_history(self, history):
        frame = history[COLUMNS].copy()
        if frame.engine_id.nunique() != 1 or len(frame) < self.length:
            raise ValueError("One engine with a complete observed history is required.")
        windows, _ = make_windows(frame, self.preprocessor, length=self.length, endpoints_only=True)
        return float(self.estimator.predict(represent(windows, "mean_slope"))[0])


def decision_record(summary, intervals, folds, diagnostic=False):
    table = summary.set_index("model")
    delta = float(table.loc["history_50", "equal_engine_mae"] - table.loc["history_30", "equal_engine_mae"])
    near = float(table.loc["history_50", "near_failure_mae"] - table.loc["history_30", "near_failure_mae"])
    interval = intervals.iloc[0]
    passed = delta < 0 and interval.ci_upper < 0 and near <= .5
    paired = folds.pivot(index="fold", columns="model", values="equal_engine_mae")
    if diagnostic:
        conclusion = "diagnostic only; no replication conclusion"
    elif passed:
        conclusion = "replication supports the benefit"
    elif delta < 0 and near <= .5:
        conclusion = "lower observed primary error; conditional evidence is inconclusive"
    elif near > .5:
        conclusion = "near-failure guardrail failed; replication does not support the benefit"
    else:
        conclusion = "primary metric did not improve; replication does not support the benefit"
    return dict(conclusion=conclusion, diagnostic=diagnostic, primary_delta=delta,
                ci_lower=float(interval.ci_lower), ci_upper=float(interval.ci_upper),
                near_failure_delta=near, guardrail_passed=near <= .5,
                engines_improved=int(interval.engines_improved), engines=int(interval.engines),
                folds_improved=int((paired.history_50 < paired.history_30).sum()), folds=len(paired),
                support=bool(passed and not diagnostic),
                uncertainty="Conditional within-fold engine bootstrap; no refitting or fold-selection uncertainty.")


def verify_prediction_population(predictions, raw, folds, endpoint_min=70):
    expected = raw.loc[raw.cycle.ge(endpoint_min), ["engine_id", "cycle", "actual_rul"]].rename(columns={"cycle": "end_cycle"})
    expected = expected.sort_values(["engine_id", "end_cycle"]).reset_index(drop=True)
    membership = {engine: fold["fold"] for fold in folds for engine in fold["valid"]}
    if set(predictions.model) != {"history_30", "history_50"}:
        raise AssertionError("Missing or unexpected procedure.")
    if predictions.duplicated(["model", "engine_id", "end_cycle"]).any():
        raise AssertionError("Duplicate prediction keys.")
    for _, group in predictions.groupby("model"):
        ordered = group.sort_values(["engine_id", "end_cycle"]).reset_index(drop=True)
        np.testing.assert_array_equal(ordered[expected.columns], expected)
        np.testing.assert_array_equal(ordered.fold, ordered.engine_id.map(membership))
        if not np.isfinite(ordered.prediction).all():
            raise AssertionError("Nonfinite predictions.")
    return len(expected)


def independent_scores(frame):
    """Scalar sums independent of the vectorized project metric helper."""
    residuals = [float(p) - float(y) for p, y in zip(frame.prediction, frame.actual_rul)]
    n = len(residuals)
    engine_errors = {}
    for engine, error in zip(frame.engine_id, residuals):
        engine_errors.setdefault(int(engine), []).append(abs(error))
    near = [abs(e) for e, y in zip(residuals, frame.actual_rul) if y <= 30]
    return dict(mae=math.fsum(map(abs, residuals)) / n,
                rmse=math.sqrt(math.fsum(e * e for e in residuals) / n),
                equal_engine_mae=math.fsum(math.fsum(v) / len(v) for v in engine_errors.values()) / len(engine_errors),
                near_failure_mae=math.fsum(near) / len(near) if near else None,
                signed_error=math.fsum(residuals) / n)


def verify_saved_metrics(out, predictions):
    checks = 0
    for filename, grouping in [("pooled_metrics.csv", ["model"]), ("fold_metrics.csv", ["model", "fold"]),
                               ("engine_metrics.csv", ["model", "engine_id"]), ("stage_metrics.csv", ["model", "stage"])]:
        for row in pd.read_csv(Path(out) / filename).to_dict("records"):
            frame = predictions.loc[predictions.model.eq(row["model"])]
            if "fold" in grouping:
                frame = frame.loc[frame.fold.eq(row["fold"])]
            if "engine_id" in grouping:
                frame = frame.loc[frame.engine_id.eq(row["engine_id"])]
            if "stage" in grouping:
                y = frame.actual_rul
                masks = {"0–30": y <= 30, "31–100": y.between(31, 100), ">100": y > 100, ">200 (subset)": y > 200}
                frame = frame.loc[masks[row["stage"]]]
            if len(frame) != row["windows"] or frame.engine_id.nunique() != row["engines"]:
                raise AssertionError("Metric population mismatch.")
            for metric, actual in independent_scores(frame).items():
                if actual is None:
                    assert pd.isna(row[metric])
                else:
                    np.testing.assert_allclose(actual, row[metric], rtol=1e-12, atol=1e-12)
                checks += 1
    return checks


def run(root, out, config, diagnostic=False):
    with forbid_official_files():
        return _run(Path(root), Path(out), config, diagnostic)


def _run(root, out, config, diagnostic):
    validate_config(config)
    runtime = environment()
    frozen_runtime = json.loads((root / "artifacts/frozen/freeze.json").read_text())["environment"]
    if runtime["python"] != frozen_runtime["python"] or runtime["packages"] != frozen_runtime["packages"]:
        raise ValueError("Use the project's pinned Python and core runtime.")
    out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    write_json(out / "config.json", config)
    effective = dict(engines=10 if diagnostic else 100, folds=2 if diagnostic else 5,
                     iterations=5 if diagnostic else 200, bootstrap_draws=100 if diagnostic else 10000)
    write_json(out / "protocol.json", {"locked_utc": utc_now(), "config_sha256": sha256(out / "config.json"),
               "diagnostic": diagnostic, "effective_run": effective, "protocol": config,
               "official_test_policy": "File-open guard rejects test_FD*.txt and RUL_FD*.txt; no official evaluation.",
               "prediction_population": "Both fitting and evaluation endpoints >=70; complete real 30/50-cycle windows."})
    source_paths = [*sorted((root / "src/fd001").glob("*.py")), root / "scripts/run_fd003_replication.py"]
    source_hashes = {}
    for source in source_paths:
        relative = source.relative_to(root)
        target = out / "source" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        source_hashes[str(relative)] = sha256(source)
    record = dict(status="running", dataset="FD003", diagnostic=diagnostic, started_utc=utc_now(),
                  environment=runtime, training_file=config["training_file"],
                  training_sha256=sha256(root / config["training_file"]),
                  config_sha256=sha256(out / "config.json"), protocol_sha256=sha256(out / "protocol.json"),
                  code_sha256=source_hashes, effective_run=effective, official_test_read=False,
                  git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip())
    write_json(out / "manifest.json", record)
    try:
        raw = load_replication_training(root, config)
        data_quality = dict(dataset="FD003", rows=len(raw), engines=int(raw.engine_id.nunique()),
                            minimum_lifetime=int(raw.groupby("engine_id").cycle.max().min()),
                            maximum_lifetime=int(raw.groupby("engine_id").cycle.max().max()),
                            missing_measurements=int(raw[COLUMNS].isna().sum().sum()),
                            duplicate_keys=int(raw.duplicated(["engine_id", "cycle"]).sum()))
        if diagnostic:
            raw = select_engines(raw, sorted(raw.engine_id.unique())[:effective["engines"]])
        data_quality.update(run_engines=int(raw.engine_id.nunique()), eligible_endpoints=int(raw.cycle.ge(70).sum()))
        write_json(out / "data_quality.json", data_quality)
        folds = replication_folds(raw.engine_id, effective["folds"], config["outer_seed"])
        write_json(out / "folds.json", folds)
        write_json(out / "fit_started.json", {"first_fit_started_utc": utc_now(), "protocol_sha256": sha256(out / "protocol.json")})
        parts, preprocessing, timings = [], [], []
        with threadpool_limits(limits=config["threads"]):
            for fold in folds:
                train, valid = [select_engines(raw, fold[k]) for k in ("train", "valid")]
                prep = Preprocessor.fit(train, fold["train"])
                preprocessing.append({"fold": fold["fold"], **prep.record()})
                reference_keys = None
                for length in config["history_lengths"]:
                    fit_start = time.perf_counter()
                    x, train_keys = feature_table(train, prep, length)
                    xv, valid_keys = feature_table(valid, prep, length)
                    if reference_keys is not None:
                        for keys, reference in zip((train_keys, valid_keys), reference_keys):
                            pd.testing.assert_frame_equal(keys, reference)
                    reference_keys = (train_keys, valid_keys)
                    estimator = HistGradientBoostingRegressor(**{**config["hgb"], "max_iter": effective["iterations"]})
                    estimator.fit(x, train_keys.actual_rul.to_numpy(np.float32))
                    fit_seconds = time.perf_counter() - fit_start
                    predicted = estimator.predict(xv)
                    name = f"history_{length}"
                    folder = out / "models" / f"fold_{fold['fold']}" / name
                    folder.mkdir(parents=True)
                    predictor = ReplicationPredictor(prep, estimator, length)
                    joblib.dump(predictor, folder / "predictor.joblib", compress=3)
                    restored = joblib.load(folder / "predictor.joblib")
                    np.testing.assert_allclose(restored.estimator.predict(xv), predicted, rtol=0, atol=1e-12)
                    probe = valid.loc[valid.engine_id.eq(valid_keys.engine_id.iloc[0]) & valid.cycle.le(70)]
                    np.testing.assert_allclose(restored.predict_history(probe), predicted[0], rtol=0, atol=1e-12)
                    write_json(folder / "config.json", dict(length=length, endpoint_min=70, parameters=estimator.get_params(), preprocessing=prep.record()))
                    parts.append(valid_keys.assign(dataset="FD003", model=name, seed=-1, fold=fold["fold"], prediction=predicted))
                    timings.append(dict(fold=fold["fold"], model=name, fit_and_features_seconds=fit_seconds,
                                        training_windows=len(x), evaluation_windows=len(xv)))
                print(f"FD003 fold {fold['fold']}/{len(folds)} complete", flush=True)
        predictions = pd.concat(parts, ignore_index=True)
        windows = verify_prediction_population(predictions, raw, folds)
        predictions.to_csv(out / "predictions.csv", index=False)
        write_json(out / "preprocessing.json", preprocessing)
        pd.DataFrame(timings).to_csv(out / "timings.csv", index=False)
        tables = summarize_predictions(predictions)
        for name, table in tables.items():
            table.to_csv(out / f"{name}.csv", index=False)
        intervals, differences = paired_engine_bootstrap(tables["engine_metrics"], [("history_50", "history_30")],
                                                       effective["bootstrap_draws"], config["bootstrap_seed"])
        intervals.to_csv(out / "paired_intervals.csv", index=False)
        differences.to_csv(out / "paired_engine_differences.csv", index=False)
        checks = verify_saved_metrics(out, pd.read_csv(out / "predictions.csv"))
        decision = decision_record(tables["summary"], intervals, tables["fold_metrics"], diagnostic)
        write_json(out / "decision.json", decision)
        write_json(out / "verification.json", dict(independent_scalar_checks=checks, unique_endpoints_per_model=windows,
                   full_reload_predictions_checked=True, causal_history_api_checked=True, official_file_guard_active=True))
        finish_run(out, time.perf_counter() - start, unique_endpoints_per_model=windows, engines=int(raw.engine_id.nunique()))
        print(tables["summary"].to_string(index=False), flush=True)
        print(decision["conclusion"], flush=True)
    except Exception as error:
        record.update(status="failed", failed_utc=utc_now(), error=f"{type(error).__name__}: {error}")
        write_json(out / "manifest.json", record)
        raise
    return out
