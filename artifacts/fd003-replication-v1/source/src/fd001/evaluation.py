import numpy as np
import pandas as pd


def errors(y, predicted):
    y, predicted = np.asarray(y, dtype=float), np.asarray(predicted, dtype=float)
    if y.ndim != 1 or y.shape != predicted.shape or not len(y) or not np.isfinite([y, predicted]).all():
        raise ValueError("Metric inputs must be finite, nonempty, aligned vectors.")
    return predicted - y


def nasa_score(y, predicted):
    """Sum, not mean: exp(-error/13)-1 if error<0, exp(error/10)-1 otherwise."""
    e = errors(y, predicted)
    return float(np.expm1(np.where(e < 0, -e / 13., e / 10.)).sum())


def metrics(frame, column="prediction"):
    e = errors(frame.actual_rul, frame[column])
    near = frame.actual_rul.to_numpy() <= 30
    per_engine = pd.Series(abs(e)).groupby(frame.engine_id.to_numpy()).mean()
    return {"windows": len(e), "engines": int(frame.engine_id.nunique()),
            "mae": float(abs(e).mean()), "rmse": float(np.sqrt(np.mean(e**2))),
            "equal_engine_mae": float(per_engine.mean()),
            "near_failure_mae": float(abs(e[near]).mean()) if near.any() else None,
            "signed_error": float(e.mean()), "negative_predictions": int((frame[column] < 0).sum())}


def summarize_predictions(predictions):
    fold_rows, pooled_rows, engine_rows, stage_rows = [], [], [], []
    for (model, seed), g in predictions.groupby(["model", "seed"], sort=True):
        pooled_rows.append(dict(model=model, seed=seed, **metrics(g)))
        for fold, f in g.groupby("fold"):
            fold_rows.append(dict(model=model, seed=seed, fold=int(fold), **metrics(f)))
        for eid, f in g.groupby("engine_id"):
            engine_rows.append(dict(model=model, seed=seed, fold=int(f.fold.iloc[0]), engine_id=int(eid), **metrics(f)))
        total_sse = np.square(g.prediction - g.actual_rul).sum()
        for label, mask in [("0–30", g.actual_rul <= 30), ("31–100", g.actual_rul.between(31, 100)),
                            (">100", g.actual_rul > 100), (">200 (subset)", g.actual_rul > 200)]:
            f = g.loc[mask]
            if len(f):
                stage_rows.append(dict(model=model, seed=seed, stage=label, **metrics(f),
                    squared_error_share=float(np.square(f.prediction-f.actual_rul).sum()/total_sse),
                    window_share=len(f)/len(g)))
    fold, pooled, engine, stage = map(pd.DataFrame, [fold_rows, pooled_rows, engine_rows, stage_rows])
    # Scores across seeds are averaged; never label mean predictions as a single-network score.
    numeric = ["mae", "rmse", "equal_engine_mae", "near_failure_mae"]
    fold_means = fold.groupby(["model", "fold"])[numeric].mean().reset_index()
    summary = pooled.groupby("model")[numeric].mean().rename(columns={"rmse": "pooled_rmse"})
    summary["mean_fold_rmse"] = fold_means.groupby("model").rmse.mean()
    summary["sd_fold_rmse"] = fold_means.groupby("model").rmse.std(ddof=1)
    return {"fold_metrics": fold, "pooled_metrics": pooled, "engine_metrics": engine,
            "stage_metrics": stage, "summary": summary.reset_index()}


def paired_engine_bootstrap(engine_metrics, comparisons, draws=10000, seed=2042):
    mean = engine_metrics.groupby(["engine_id", "fold", "model"]).mae.mean().reset_index()
    wide = mean.pivot(index=["engine_id", "fold"], columns="model", values="mae").sort_index()
    rng = np.random.default_rng(seed)
    fold_ids = wide.index.get_level_values("fold").to_numpy()
    indices = np.concatenate([rng.choice(np.flatnonzero(fold_ids == f), size=(draws, (fold_ids == f).sum()), replace=True)
                              for f in np.unique(fold_ids)], axis=1)
    rows, differences = [], []
    for candidate, reference in comparisons:
        d = (wide[candidate] - wide[reference]).to_numpy()
        if not np.isfinite(d).all():
            raise ValueError("Paired engine sets differ.")
        lo, hi = np.quantile(d[indices].mean(axis=1), [.025, .975])
        rows.append(dict(candidate=candidate, reference=reference, engine_mae_delta=float(d.mean()),
                         ci_lower=float(lo), ci_upper=float(hi), engines_improved=int((d < 0).sum()), engines=len(d)))
        differences.extend(dict(engine_id=int(e), fold=int(f), candidate=candidate, reference=reference, mae_delta=float(v))
                           for (e, f), v in zip(wide.index, d))
    return pd.DataFrame(rows), pd.DataFrame(differences)

