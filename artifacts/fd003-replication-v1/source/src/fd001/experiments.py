"""Versioned development runs, with outer engines excluded from training selection."""
from pathlib import Path
import json
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from .data import load_training, select_engines
from .splitting import engine_folds
from .preprocessing import Preprocessor
from .features import make_windows, represent, shuffled_summary, feature_names
from .models import FittedPredictor, configure_torch
from .training import fit_neural, benchmark
from .evaluation import summarize_predictions, paired_engine_bootstrap
from .artifacts import start_run, finish_run, write_json


def save_predictor(predictor, folder, X, expected):
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump(predictor, folder / "predictor.joblib", compress=3)
    write_json(folder / "preprocessing.json", predictor.preprocessor.record())
    restored = joblib.load(folder / "predictor.joblib")
    np.testing.assert_allclose(restored.predict_windows(X[:8]), expected[:8], atol=1e-5, rtol=1e-6)
    return (folder / "predictor.joblib").stat().st_size


def run_development(root, out, config, stage):
    configure_torch()
    start = time.perf_counter()
    out = start_run(root, out, {**config, "stage": stage})
    raw = load_training(root)
    folds = engine_folds(raw.engine_id.unique(), config["outer_seed"], config["inner_seed"])
    write_json(out / "folds.json", folds)
    predictions, timings, learning = [], [], []
    with threadpool_limits(limits=4):
        for split in folds[:config.get("fold_limit", 5)]:
            k = split["fold"]
            tr, va = (select_engines(raw, split[f"outer_{s}"]) for s in ["train", "valid"])
            prep = Preprocessor.fit(tr, split["outer_train"])
            X, kt = make_windows(tr, prep)
            Xv, kv = make_windows(va, prep)
            y = kt.actual_rul.to_numpy(dtype=np.float32)
            yv = kv.actual_rul.to_numpy(dtype=np.float32)
            if stage == "temporal":
                variants = [(name, None) for name in config["representations"]]
                variants += [(f"summary_shuffled_{s}", s) for s in config["shuffle_seeds"]]
                for name, shuffle_seed in variants:
                    fit_start = time.perf_counter()
                    features = represent(X, name) if shuffle_seed is None else shuffled_summary(X, shuffle_seed)
                    estimator = HistGradientBoostingRegressor(**config["hgb"])
                    estimator.fit(features, y)
                    fit_seconds = time.perf_counter()-fit_start
                    predictor = FittedPredictor(prep, estimator, name if shuffle_seed is None else "summary",
                                                name, shuffle_seed)
                    p = predictor.predict_windows(Xv)
                    frame = kv.assign(fold=k, model=name, seed=-1, prediction=p)
                    predictions.append(frame)
                    folder = out / f"models/fold_{k}/{name}"
                    size = save_predictor(predictor, folder, Xv, p)
                    write_json(folder / "model_config.json", {"parameters": estimator.get_params(), "shuffle_seed": shuffle_seed,
                               "features": feature_names(prep.features, predictor.representation)})
                    timings.append(dict(fold=k, model=name, seed=-1, selection_seconds=0., refit_seconds=fit_seconds,
                        total_fit_seconds=fit_seconds, artifact_bytes=size, input_features=features.shape[1],
                        **benchmark(predictor, Xv)))
                    print(f"temporal fold={k} model={name} fit={fit_seconds:.2f}s", flush=True)
            elif stage == "neural":
                ti, vi = (select_engines(raw, split[f"inner_{s}"]) for s in ["train", "valid"])
                iprep = Preprocessor.fit(ti, split["inner_train"])
                Xi, ki = make_windows(ti, iprep)
                Xj, kj = make_windows(vi, iprep)
                yi, yj = ki.actual_rul.to_numpy(dtype=np.float32), kj.actual_rul.to_numpy(dtype=np.float32)
                for kind in config["neural"]["architectures"]:
                    for seed in config["neural"]["seeds"]:
                        fit_start = time.perf_counter()
                        inner, epochs, history = fit_neural(Xi, yi, kind, seed, config["neural"], (Xj, yj))
                        selection_seconds = time.perf_counter()-fit_start
                        folder = out / f"models/fold_{k}/{kind}_seed_{seed}"
                        inner_predictor = FittedPredictor(iprep, inner, "mean_slope" if kind != "lstm" else "sequence", kind)
                        save_predictor(inner_predictor, folder / "inner_selection", Xj, inner.predict(Xj))
                        fit_start = time.perf_counter()
                        estimator, _, refit_history = fit_neural(X, y, kind, seed, config["neural"], epochs=epochs)
                        refit_seconds = time.perf_counter()-fit_start
                        predictor = FittedPredictor(prep, estimator, inner_predictor.representation, kind)
                        p = predictor.predict_windows(Xv)
                        predictions.append(kv.assign(fold=k, model=kind, seed=seed, prediction=p))
                        size = save_predictor(predictor, folder, Xv, p)
                        write_json(folder / "model_config.json", {"kind": kind, "seed": seed, "selected_epoch": epochs,
                            "neural": config["neural"], "target_mean": estimator.target_mean, "target_scale": estimator.target_scale,
                            "summary_scaling": "fit only on current training windows" if kind != "lstm" else "none"})
                        learning.extend(dict(fold=k, model=kind, seed=seed, phase="inner", **r) for r in history)
                        learning.extend(dict(fold=k, model=kind, seed=seed, phase="refit", **r) for r in refit_history)
                        timings.append(dict(fold=k, model=kind, seed=seed, selected_epoch=epochs, visited_epochs=len(history),
                            selection_seconds=selection_seconds, refit_seconds=refit_seconds,
                            total_fit_seconds=selection_seconds+refit_seconds, artifact_bytes=size,
                            parameters=sum(p.numel() for p in estimator.network.parameters()), **benchmark(predictor, Xv)))
                        print(f"neural fold={k} model={kind} seed={seed} epochs={epochs}/{len(history)} "
                              f"fit={selection_seconds+refit_seconds:.1f}s", flush=True)
            else:
                raise ValueError(stage)
            # Incremental recovery data, never presented as a completed run until all checks pass.
            pd.concat(predictions).to_csv(out / "predictions.csv", index=False)
            pd.DataFrame(timings).to_csv(out / "timings.csv", index=False)
            if learning: pd.DataFrame(learning).to_csv(out / "learning_history.csv", index=False)
    p = pd.concat(predictions).sort_values(["model", "seed", "engine_id", "end_cycle"]).reset_index(drop=True)
    if p.duplicated(["model", "seed", "engine_id", "end_cycle"]).any():
        raise AssertionError("Duplicate prediction identifiers.")
    lifetime = raw.groupby("engine_id").cycle.max()
    if not np.array_equal(p.actual_rul+p.end_cycle, p.engine_id.map(lifetime)):
        raise AssertionError("Misaligned prediction labels.")
    p.to_csv(out / "predictions.csv", index=False)
    tables = summarize_predictions(p)
    for name, table in tables.items(): table.to_csv(out / f"{name}.csv", index=False)
    if stage == "temporal":
        comparisons = [("latest_mean_slope", "latest_mean"), ("summary", "latest_mean_std"), ("mean_slope", "summary"),
                       ("summary", "latest"), ("summary", "flattened")]
        comparisons += [("summary", f"summary_shuffled_{s}") for s in config["shuffle_seeds"]]
    else:
        comparisons = [("mlp", "lstm"), ("hybrid", "lstm"), ("hybrid", "mlp")]
    available = set(p.model)
    comparisons = [c for c in comparisons if set(c) <= available]
    if comparisons:
        intervals, differences = paired_engine_bootstrap(tables["engine_metrics"], comparisons,
                                                        config["bootstrap_draws"], config["bootstrap_seed"])
        intervals.to_csv(out / "paired_intervals.csv", index=False)
        differences.to_csv(out / "paired_engine_differences.csv", index=False)
    finish_run(out, time.perf_counter()-start, diagnostic=config.get("fold_limit", 5) < 5,
               unique_windows=int(p[["engine_id", "end_cycle"]].drop_duplicates().shape[0]))
    return out
