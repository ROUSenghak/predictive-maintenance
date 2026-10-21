"""Development-only HGB ablations, nested selection, and fitting diagnostics.

The outer engines never select configurations. Existing experiment directories
and predictors are inputs only. All new fits go to a new output directory.
"""
from dataclasses import dataclass
from pathlib import Path
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

from .artifacts import start_run, finish_run, sha256, write_json
from .data import COLUMNS, load_training, select_engines
from .evaluation import metrics, summarize_predictions, paired_engine_bootstrap
from .features import make_windows, represent
from .preprocessing import Preprocessor
from .splitting import assert_disjoint


def feature_table(frame, prep, length, endpoint_min, age=False):
    """Causal summaries plus optional observed age; common endpoint eligibility."""
    if endpoint_min < length:
        raise ValueError("Minimum endpoint must accommodate the complete history.")
    windows, keys = make_windows(frame, prep, length=length)
    keep = keys.end_cycle.to_numpy() >= endpoint_min
    values = represent(windows[keep], "mean_slope")
    keys = keys.loc[keep].reset_index(drop=True)
    if age:
        values = np.column_stack([values, keys.end_cycle.to_numpy(float)])
    return values, keys


@dataclass
class ImprovementPredictor:
    preprocessor: object
    estimator: object
    length: int
    age: bool

    def predict_history(self, history):
        frame = history[COLUMNS].copy()
        if frame.engine_id.nunique() != 1 or len(frame) < self.length:
            raise ValueError("One engine with a complete observed history is required.")
        windows, keys = make_windows(frame, self.preprocessor, length=self.length, endpoints_only=True)
        x = represent(windows, "mean_slope")
        if self.age:
            x = np.column_stack([x, keys.end_cycle.to_numpy(float)])
        return float(self.estimator.predict(x)[0])


def estimator_parameters(profile, iterations, config, warm_start=False):
    return {**{k: v for k, v in profile.items() if k != "name"},
            "loss": "squared_error", "max_iter": int(iterations),
            "early_stopping": False, "random_state": config["random_state"],
            "warm_start": warm_start}


def score_values(keys, values):
    return metrics(keys.assign(prediction=values))


def aggregate_inner(records):
    """Pool equal-engine scores with engine counts, not unequal fold averages."""
    frame = pd.DataFrame(records)
    keys = ["panel", "age", "length", "profile", "iterations", "complexity"]
    rows = []
    for identifiers, group in frame.groupby(keys, sort=True):
        row = dict(zip(keys, identifiers))
        row["inner_folds"] = len(group)
        for prefix in ["train", "valid"]:
            engine_weights = group[f"{prefix}_engines"].to_numpy(float)
            window_weights = group[f"{prefix}_windows"].to_numpy(float)
            near_weights = group[f"{prefix}_near_windows"].to_numpy(float)
            for field in ["equal_engine_mae", "mae", "signed_error", "rmse", "near_failure_mae"]:
                values = group[f"{prefix}_{field}"].to_numpy(float)
                weights = engine_weights if field == "equal_engine_mae" else (
                    near_weights if field == "near_failure_mae" else window_weights)
                row[f"{prefix}_{field}"] = float(np.sqrt(np.average(values**2, weights=weights))
                    if field == "rmse" else np.average(values, weights=weights))
        rows.append(row)
    return pd.DataFrame(rows)


def choose_candidate(candidates, reference, allowance):
    """Guardrail and ranking use inner validation data exclusively."""
    candidates = candidates.copy()
    bound = float(reference["valid_near_failure_mae"]) + allowance
    eligible = candidates.loc[candidates.valid_near_failure_mae <= bound]
    if eligible.empty:
        raise ValueError("No candidate meets the guardrail; baseline must be included.")
    order = ["valid_equal_engine_mae", "complexity", "age", "length", "profile", "iterations"]
    selected = eligible.sort_values(order, kind="stable").iloc[0].to_dict()
    selected["near_failure_bound"] = bound
    selected["eligible_candidates"] = len(eligible)
    selected["total_candidates"] = len(candidates)
    return selected


def inner_partitions(outer, config):
    ids = np.array(sorted(outer["outer_train"]))
    result = []
    cv = KFold(config["inner_folds"], shuffle=True, random_state=config["inner_seed"] + outer["fold"])
    for number, (train, valid) in enumerate(cv.split(ids), 1):
        tr, va = ids[train].tolist(), ids[valid].tolist()
        assert_disjoint(tr, va, outer["outer_valid"])
        result.append({"inner_fold": number, "train": tr, "valid": va})
    return result


def _record_scores(metadata, train_keys, train_prediction, valid_keys, valid_prediction):
    record = dict(metadata)
    for label, keys, predicted in [("train", train_keys, train_prediction),
                                   ("valid", valid_keys, valid_prediction)]:
        record.update({f"{label}_{k}": v for k, v in score_values(keys, predicted).items()})
        record[f"{label}_near_windows"] = int(keys.actual_rul.le(30).sum())
    return record


def run(root, out, config):
    start = time.perf_counter()
    root, out = Path(root), Path(out)
    source = root / "artifacts/temporal"
    manifest = json.loads((source / "manifest.json").read_text())
    for name in ["folds.json", "predictions.csv", "config.json"]:
        if sha256(source / name) != manifest["artifacts_sha256"][name]:
            raise ValueError(f"Archived source changed: {name}")
    base_config = json.loads((source / "config.json").read_text())
    profiles = {p["name"]: p for p in config["profiles"]}
    expected_parameters = estimator_parameters(profiles["baseline"], 200, config)
    assert all(expected_parameters[k] == v for k, v in base_config["hgb"].items())
    start_run(root, out, config)
    write_json(out / "source_hashes.json", {str((source / n).relative_to(root)): sha256(source / n)
        for n in ["manifest.json", "folds.json", "predictions.csv", "config.json"]})
    # Preserve the exact new runner alongside the run, independent of future edits.
    (out / "runner_source.py").write_text(Path(__file__).read_text())
    raw = load_training(root)
    assert sha256(root / "data/raw/cmapss_data/train_FD001.txt") == manifest["training_sha256"]
    folds = json.loads((root / config["outer_folds_source"]).read_text())
    write_json(out / "folds.json", folds)
    inner_records, all_aggregates, choices, prediction_parts, training_scores, preprocessors = [], [], [], [], [], []
    split_records, equivalence = [], []
    saved = pd.read_csv(source / "predictions.csv")
    saved = saved.loc[saved.model.eq("mean_slope")].sort_values(["engine_id", "end_cycle"])
    with threadpool_limits(limits=config["threads"]):
        for outer in folds:
            fold = outer["fold"]
            fold_records = []
            for inner in inner_partitions(outer, config):
                split_records.append({"fold": fold, **inner})
                train, valid = [select_engines(raw, inner[k]) for k in ["train", "valid"]]
                prep = Preprocessor.fit(train, inner["train"])
                preprocessors.append({"fold": fold, "inner_fold": inner["inner_fold"], **prep.record()})
                x_train, k_train = feature_table(train, prep, 30, 30)
                x_valid, k_valid = feature_table(valid, prep, 30, 30)
                y_train = k_train.actual_rul.to_numpy(np.float32)
                for age in [False, True]:
                    a = np.column_stack([x_train, k_train.end_cycle]) if age else x_train
                    b = np.column_stack([x_valid, k_valid.end_cycle]) if age else x_valid
                    for profile in config["profiles"]:
                        estimator = HistGradientBoostingRegressor(**estimator_parameters(
                            profile, config["iterations"][0], config, warm_start=True))
                        # Warm start extends the same training fit; never carries state across splits.
                        for iterations in config["iterations"]:
                            estimator.set_params(max_iter=iterations)
                            estimator.fit(a, y_train)
                            record = _record_scores(
                                {"fold": fold, "inner_fold": inner["inner_fold"], "panel": "native30",
                                 "age": age, "length": 30, "profile": profile["name"], "iterations": iterations,
                                 "complexity": profile["max_leaf_nodes"] * iterations},
                                k_train, estimator.predict(a), k_valid, estimator.predict(b))
                            fold_records.append(record)
                    print(f"fold={fold} inner={inner['inner_fold']} age={age}: tuning trajectories complete", flush=True)
                # History length is the only varying factor: matching endpoints in both partitions.
                for length in config["history_lengths"]:
                    a, ka = feature_table(train, prep, length, config["history_common_endpoint"])
                    b, kb = feature_table(valid, prep, length, config["history_common_endpoint"])
                    estimator = HistGradientBoostingRegressor(**estimator_parameters(profiles["baseline"], 200, config))
                    estimator.fit(a, ka.actual_rul.to_numpy(np.float32))
                    fold_records.append(_record_scores(
                        {"fold": fold, "inner_fold": inner["inner_fold"], "panel": "common70",
                         "age": False, "length": length, "profile": "baseline", "iterations": 200,
                         "complexity": profiles["baseline"]["max_leaf_nodes"] * 200},
                        ka, estimator.predict(a), kb, estimator.predict(b)))
            inner_records.extend(fold_records)
            aggregated = aggregate_inner(fold_records)
            aggregated["fold"] = fold
            all_aggregates.append(aggregated)
            native = aggregated.loc[aggregated.panel.eq("native30")]
            reference = native.loc[~native.age & native.profile.eq("baseline") & native.iterations.eq(200)].iloc[0]
            history = aggregated.loc[aggregated.panel.eq("common70")]
            history_reference = history.loc[history.length.eq(30)].iloc[0]
            allowance = config["selection"]["near_failure_mae_allowance_cycles"]
            selected = {
                "tuned": choose_candidate(native.loc[~native.age], reference, allowance),
                "age_tuned_selection": choose_candidate(native, reference, allowance),
                "history_selection": choose_candidate(history, history_reference, allowance)}
            choices.extend({"fold": fold, "procedure": name, **row} for name, row in selected.items())
            # Lock and persist selection before accessing this outer validation partition.
            write_json(out / f"selection_fold_{fold}.json", selected)
            train, valid = [select_engines(raw, outer[k]) for k in ["outer_train", "outer_valid"]]
            prep = Preprocessor.fit(train, outer["outer_train"])
            preprocessors.append({"fold": fold, "inner_fold": 0, **prep.record()})
            plans = [
                ("baseline", "native30", 30, False, "baseline", 200),
                ("age", "native30", 30, True, "baseline", 200),
                *[(name, "native30", int(row["length"]), bool(row["age"]), row["profile"], int(row["iterations"]))
                  for name, row in selected.items() if name != "history_selection"],
                *[(f"history_{length}", "common70", length, False, "baseline", 200)
                  for length in config["history_lengths"]],
                ("history_selection", "common70", int(selected["history_selection"]["length"]), False, "baseline", 200)]
            prediction_cache = {}
            for name, panel, length, age, profile_name, iterations in plans:
                endpoint = 30 if panel == "native30" else config["history_common_endpoint"]
                cache_key = (panel, length, age, profile_name, iterations)
                if cache_key not in prediction_cache:
                    a, ka = feature_table(train, prep, length, endpoint, age)
                    b, kb = feature_table(valid, prep, length, endpoint, age)
                    estimator = HistGradientBoostingRegressor(**estimator_parameters(profiles[profile_name], iterations, config))
                    estimator.fit(a, ka.actual_rul.to_numpy(np.float32))
                    train_p, valid_p = estimator.predict(a), estimator.predict(b)
                    folder = out / "models" / f"fold_{fold}" / name
                    folder.mkdir(parents=True)
                    predictor = ImprovementPredictor(prep, estimator, length, age)
                    joblib.dump(predictor, folder / "predictor.joblib", compress=3)
                    restored = joblib.load(folder / "predictor.joblib")
                    np.testing.assert_allclose(restored.estimator.predict(b[:10]), valid_p[:10], rtol=0, atol=1e-12)
                    write_json(folder / "config.json", {"length": length, "age": age, "endpoint_min": endpoint,
                        "parameters": estimator.get_params(), "preprocessing": prep.record()})
                    prediction_cache[cache_key] = (ka, train_p, kb, valid_p, str(folder.relative_to(out)))
                ka, train_p, kb, valid_p, model_path = prediction_cache[cache_key]
                prediction_parts.append(kb.assign(panel=panel, model=name, seed=-1, fold=fold, prediction=valid_p))
                training_scores.append(_record_scores(
                    {"fold": fold, "model": name, "panel": panel, "length": length, "age": age,
                     "profile": profile_name, "iterations": iterations, "model_path": model_path},
                    ka, train_p, kb, valid_p))
                if name == "baseline":
                    archived = saved.loc[saved.fold.eq(fold)]
                    np.testing.assert_array_equal(kb[["engine_id", "end_cycle"]], archived[["engine_id", "end_cycle"]])
                    np.testing.assert_allclose(valid_p, archived.prediction, rtol=0, atol=1e-10)
                    equivalence.append({"fold": fold, "max_absolute_difference": float(np.max(abs(valid_p-archived.prediction)))})
            # Incremental files remain explicitly incomplete until final verification.
            pd.DataFrame(inner_records).to_csv(out / "inner_learning_curves.csv", index=False)
            pd.concat(all_aggregates).to_csv(out / "inner_candidates.csv", index=False)
            pd.DataFrame(choices).to_csv(out / "selected_configurations.csv", index=False)
            pd.concat(prediction_parts).to_csv(out / "predictions.csv", index=False)
            pd.DataFrame(training_scores).to_csv(out / "fit_diagnostics.csv", index=False)
            write_json(out / "inner_folds.json", split_records)
            write_json(out / "preprocessing.json", preprocessors)
            print(f"fold={fold}: locked selections and outer evaluation saved ({time.perf_counter()-start:.1f}s)", flush=True)
    predictions = pd.concat(prediction_parts, ignore_index=True)
    assert not predictions.duplicated(["model", "engine_id", "end_cycle"]).any()
    for name, group in predictions.groupby("model"):
        endpoint = 30 if group.panel.iloc[0] == "native30" else config["history_common_endpoint"]
        expected = raw.loc[raw.cycle.ge(endpoint), ["engine_id", "cycle", "actual_rul"]].rename(columns={"cycle":"end_cycle"})
        expected = expected.sort_values(["engine_id", "end_cycle"])
        observed = group.sort_values(["engine_id", "end_cycle"])
        np.testing.assert_array_equal(observed[["engine_id", "end_cycle", "actual_rul"]], expected)
        assert group.engine_id.nunique() == 100
    tables = summarize_predictions(predictions)
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
    comparisons = [("age", "baseline"), ("tuned", "baseline"), ("age_tuned_selection", "baseline"),
                   ("history_50", "history_30"), ("history_70", "history_30"), ("history_selection", "history_30")]
    intervals, differences = paired_engine_bootstrap(tables["engine_metrics"], comparisons,
                                                     config["bootstrap_draws"], config["bootstrap_seed"])
    intervals.to_csv(out / "paired_intervals.csv", index=False)
    differences.to_csv(out / "paired_engine_differences.csv", index=False)
    pd.DataFrame(equivalence).to_csv(out / "baseline_reproduction.csv", index=False)
    finish_run(out, time.perf_counter()-start, outer_folds=5, inner_folds=3,
               official_test_read=False, unique_models=predictions.model.nunique(),
               unique_native_windows=17731, unique_common_windows=int(raw.cycle.ge(70).sum()))
    print(tables["pooled_metrics"].to_string(index=False), flush=True)
    return out
