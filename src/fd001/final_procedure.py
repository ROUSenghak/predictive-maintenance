"""Development selection, engine calibration, immutable freeze, then official endpoint test."""
from pathlib import Path
from datetime import datetime, timezone
import json
import shutil
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from .artifacts import start_run, finish_run, write_json, sha256, environment
from .data import load_training, load_measurements, select_engines
from .splitting import reliability_split, assert_disjoint
from .preprocessing import Preprocessor
from .features import make_windows, represent
from .models import FittedPredictor, configure_torch
from .training import fit_neural, benchmark
from .experiments import save_predictor
from .evaluation import metrics, nasa_score, summarize_predictions
from .uncertainty import evaluate_uncertainty
from .warnings import evaluate_warnings


def choose_model(temporal, neural, config):
    records = []
    for directory in [temporal, neural]:
        manifest = json.loads((directory / "manifest.json").read_text())
        if manifest["status"] != "complete" or manifest.get("diagnostic"):
            raise ValueError("Model selection requires completed five-fold development runs.")
        if json.loads((directory / 'config.json').read_text())['selection'] != config:
            raise ValueError("Selection rule differs from the rule saved before development runs.")
        records.append(manifest)
    if records[0]['environment']['packages'] != records[1]['environment']['packages'] or records[0]['training_sha256'] != records[1]['training_sha256']:
        raise ValueError("Development runs use different core environments or data.")
    if json.loads((temporal/'folds.json').read_text()) != json.loads((neural/'folds.json').read_text()):
        raise ValueError("Development runs use different engine folds.")
    table = pd.concat([pd.read_csv(p / "summary.csv") for p in [temporal, neural]], ignore_index=True)
    table = table.loc[table.model.isin(config["priority"])].copy()
    best = float(table[config["primary"]].min())
    eligible = set(table.loc[table[config["primary"]] <= best+config["simplicity_tolerance_cycles"], "model"])
    selected = next(name for name in config["priority"] if name in eligible)
    return selected, table, {"selected": selected, "best_observed_primary": best,
        "eligible_within_tolerance": sorted(eligible), "rule": config,
        "source_manifests": {str(p): sha256(p / "manifest.json") for p in [temporal, neural]}}


def run_reliability(root, out, config, temporal, neural):
    configure_torch()
    start = time.perf_counter()
    selected, candidates, selection = choose_model(temporal, neural, config["selection"])
    out = start_run(root, out, {**config, "stage": "reliability", "selected": selected})
    candidates.to_csv(out / "selection_candidates.csv", index=False)
    write_json(out / "selection.json", selection)
    split = reliability_split(np.arange(1, 101), config["reliability"]["split_seed"])
    write_json(out / "split.json", split)
    raw = load_training(root)
    tr = select_engines(raw, split["train"])
    prep = Preprocessor.fit(tr, split["train"])
    X, keys = make_windows(tr, prep)
    y = keys.actual_rul.to_numpy(dtype=np.float32)
    with threadpool_limits(limits=4):
        fit_start = time.perf_counter()
        if selected in config["neural"]["architectures"]:
            ids = np.random.default_rng(config["inner_seed"]+100).permutation(split["train"])
            inner_va, inner_tr = sorted(ids[:12]), sorted(ids[12:])
            assert_disjoint(inner_tr, inner_va, split["calibration"], split["evaluation"])
            ip = Preprocessor.fit(select_engines(raw, inner_tr), inner_tr)
            Xi, ki = make_windows(select_engines(raw, inner_tr), ip)
            Xv, kv = make_windows(select_engines(raw, inner_va), ip)
            seed = config["selection"]["neural_final_seed"]
            inner, epochs, history = fit_neural(Xi, ki.actual_rul.to_numpy(dtype=np.float32), selected, seed,
                config["neural"], (Xv, kv.actual_rul.to_numpy(dtype=np.float32)))
            save_predictor(FittedPredictor(ip, inner, "sequence", selected), out / "inner_selection", Xv, inner.predict(Xv))
            write_json(out / "inner_split.json", {"train": inner_tr, "valid": inner_va, "epochs": epochs, "seed": seed})
            pd.DataFrame(history).to_csv(out / "inner_learning.csv", index=False)
            estimator, _, history = fit_neural(X, y, selected, seed, config["neural"], epochs=epochs)
            pd.DataFrame(history).to_csv(out / "refit_learning.csv", index=False)
            representation = "sequence" if selected == "lstm" else "mean_slope"
        else:
            estimator = HistGradientBoostingRegressor(**config["hgb"]).fit(represent(X, selected), y)
            representation = selected
        predictor = FittedPredictor(prep, estimator, representation, selected)
        fit_seconds = time.perf_counter()-fit_start
        save_predictor(predictor, out / "model", X[:8], predictor.predict_windows(X[:8]))
        frames = {}
        for part in ["calibration", "evaluation"]:
            Xp, kp = make_windows(select_engines(raw, split[part]), prep)
            frames[part] = kp.assign(prediction=predictor.predict_windows(Xp), model=selected, seed=-1, fold=0)
            frames[part].to_csv(out / f"{part}_predictions.csv", index=False)
        write_json(out / "timings.json", {"fit_seconds": fit_seconds, **benchmark(predictor, Xp)})
    scores, coverage, stages, evaluation, widths = evaluate_uncertainty(frames["calibration"], frames["evaluation"], config["reliability"])
    scores.to_csv(out / "calibration_scores.csv", index=False)
    coverage.to_csv(out / "coverage.csv", index=False)
    stages.to_csv(out / "coverage_by_stage.csv", index=False)
    # Bands are archived as an empirical experiment; the demonstration makes no calibrated interval claim.
    write_json(out / "uncertainty.json", {"half_widths": widths, "nominal_coverage": 1-config["reliability"]["alpha"],
        "display_interval": False, "reason": "Development engines reused for selection; only 20 evaluation engines; no validated operational coverage guarantee.",
        "protocol": config["reliability"]})
    engines, replay, warning_summary = evaluate_warnings(evaluation, config["warning"])
    engines.to_csv(out / "warning_engines.csv", index=False)
    replay.to_csv(out / "replay_predictions.csv", index=False)
    write_json(out / "warning_metrics.json", warning_summary)
    write_json(out / "evaluation_metrics.json", metrics(evaluation))
    for name, table in summarize_predictions(frames["evaluation"]).items():
        table.to_csv(out / f"evaluation_{name}.csv", index=False)
    finish_run(out, time.perf_counter()-start, official_test_read=False)
    return out


FROZEN_CODE = ["data.py", "splitting.py", "preprocessing.py", "features.py", "models.py", "training.py", "experiments.py", "evaluation.py", "warnings.py", "uncertainty.py", "final_procedure.py"]


def freeze(root, procedure, out):
    procedure, out = Path(procedure), Path(out)
    manifest = json.loads((procedure / "manifest.json").read_text())
    if manifest["status"] != "complete":
        raise ValueError("Cannot freeze an incomplete procedure.")
    for relative, expected in manifest["artifacts_sha256"].items():
        if sha256(procedure / relative) != expected:
            raise ValueError(f"Changed reliability artifact: {relative}")
    out.mkdir(parents=True, exist_ok=False)
    files = ["config.json", "selection.json", "split.json", "uncertainty.json", "model/predictor.joblib", "model/preprocessing.json"]
    for relative in files:
        destination = out / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(procedure / relative, destination)
    write_json(out / "freeze.json", {"frozen_utc": datetime.now(timezone.utc).isoformat(),
        "source_reliability_manifest_sha256": sha256(procedure / "manifest.json"),
        "frozen_artifacts_sha256": {f: sha256(out / f) for f in files},
        "code_sha256": {f"src/fd001/{f}": sha256(root / "src/fd001" / f) for f in FROZEN_CODE},
        "environment": environment(), "official_test_results_opened_in_this_implementation": False,
        "historical_access_caveat": "Original Notebook 01 read official test input and labels for shapes; no model evaluation identified in the audit.",
        "endpoint_policy": "last observed window per engine; first measurement left-padded for histories shorter than 30",
        "prediction_policy": "uncapped targets; no prediction clipping; no test tuning",
        "warning_policy": "Only complete development evaluation trajectories support observed warning replay.",
        "deployment_model": "Exact 60-training-engine model retained; calibration engines never added to fitting."})
    return out


def verify_freeze(root, frozen):
    record = json.loads((frozen / "freeze.json").read_text())
    for relative, expected in record["frozen_artifacts_sha256"].items():
        if sha256(frozen / relative) != expected:
            raise ValueError(f"Frozen artifact changed: {relative}")
    for relative, expected in record["code_sha256"].items():
        if sha256(root / relative) != expected:
            raise ValueError(f"Frozen inference/evaluation code changed: {relative}")
    if environment()["packages"] != record["environment"]["packages"]:
        raise ValueError("Frozen core dependency versions differ.")
    return record


def evaluate_test(root, frozen, out):
    configure_torch()
    frozen, out = Path(frozen), Path(out)
    record = verify_freeze(root, frozen)
    config = json.loads((frozen / "config.json").read_text())
    start = time.perf_counter()
    out = start_run(root, out, {"stage": "official_test", "frozen_sha256": sha256(frozen / "freeze.json"), "procedure": config})
    predictor = joblib.load(frozen / "model/predictor.joblib")
    input_path = root / "data/raw/cmapss_data/test_FD001.txt"
    raw = load_measurements(input_path)
    if not np.array_equal(np.sort(raw.engine_id.unique()), np.arange(1, 101)):
        raise ValueError("Official FD001 test engine IDs must be 1..100.")
    X, keys = make_windows(raw, predictor.preprocessor, endpoints_only=True)
    with threadpool_limits(limits=4):
        keys["prediction"] = predictor.predict_windows(X)
    # Persist predictions before opening official RUL labels.
    keys.to_csv(out / "predictions_before_labels.csv", index=False)
    predicted_utc = datetime.now(timezone.utc).isoformat()
    labels_path = root / "data/raw/cmapss_data/RUL_FD001.txt"
    labels = np.loadtxt(labels_path)
    if labels.shape != (100,) or not np.isfinite(labels).all() or (labels < 0).any():
        raise ValueError("Expected one nonnegative uncapped official endpoint RUL per test engine.")
    keys["actual_rul"] = keys.engine_id.map(dict(enumerate(labels, 1)))
    keys.to_csv(out / "predictions.csv", index=False)
    result = {**metrics(keys), "nasa_asymmetric_score_sum": nasa_score(keys.actual_rul, keys.prediction),
        "short_histories": int((keys.padded_cycles > 0).sum()), "target": "uncapped_RUL",
        "sampling": "one last observed endpoint per official test engine", "warning_replay": "unavailable: trajectories are truncated"}
    write_json(out / "metrics.json", result)
    write_json(out / "access_record.json", {"frozen_utc": record["frozen_utc"], "prediction_saved_utc": predicted_utc,
        "labels_read_after_predictions": True, "test_inputs_sha256": sha256(input_path), "test_labels_sha256": sha256(labels_path),
        "frozen_sha256": sha256(frozen / "freeze.json")})
    finish_run(out, time.perf_counter()-start, official_test_read=True)
    return out
