import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from fd001.data import COLUMNS, MEASUREMENTS
from fd001.preprocessing import Preprocessor
from fd001.improvements import (
    feature_table, inner_partitions, choose_candidate, aggregate_inner, ImprovementPredictor,
)


def fixture():
    rows = [[engine, t] + [float(j + t*(j % 3-1) + engine) for j in range(24)]
            for engine in [1, 2] for t in range(1, 81)]
    return pd.DataFrame(rows, columns=COLUMNS).assign(actual_rul=lambda f: 80-f.cycle)


def test_common_endpoints_age_and_future_label_exclusion():
    frame = fixture()
    prep = Preprocessor.fit(frame[frame.engine_id == 1], [1])
    keys = []
    for length in [30, 50, 70]:
        x, k = feature_table(frame, prep, length, 70, age=True)
        keys.append(k)
        np.testing.assert_array_equal(x[:, -1], k.end_cycle)
        changed = frame.copy()
        changed.actual_rul = -999
        changed.loc[changed.cycle > 70, MEASUREMENTS] += 1e6
        altered, _ = feature_table(changed, prep, length, 70, age=True)
        np.testing.assert_array_equal(x[[0, 11]], altered[[0, 11]])
    for k in keys[1:]:
        pd.testing.assert_frame_equal(keys[0], k)


def test_nested_engine_isolation_and_guardrail():
    outer = {"fold": 1, "outer_train": list(range(1, 81)), "outer_valid": list(range(81, 101))}
    splits = inner_partitions(outer, {"inner_folds": 3, "inner_seed": 13042})
    assert sorted(e for split in splits for e in split["valid"]) == outer["outer_train"]
    for split in splits:
        assert not set(split["train"]) & set(split["valid"])
        assert not (set(split["train"]) | set(split["valid"])) & set(outer["outer_valid"])
    rows = pd.DataFrame([
        dict(profile="baseline", valid_equal_engine_mae=20., valid_near_failure_mae=4.,
             complexity=3000, age=False, length=30, iterations=200),
        dict(profile="overfit", valid_equal_engine_mae=18., valid_near_failure_mae=6.,
             complexity=12400, age=True, length=30, iterations=400)])
    selected = choose_candidate(rows, rows.iloc[0], .5)
    assert selected["profile"] == "baseline"
    assert selected["eligible_candidates"] == 1


def test_warm_start_equals_fresh_fit_and_predictor_ignores_labels():
    frame = fixture()
    prep = Preprocessor.fit(frame[frame.engine_id == 1], [1])
    x, keys = feature_table(frame, prep, 30, 30, age=True)
    params = dict(max_iter=4, min_samples_leaf=3, random_state=42, early_stopping=False)
    with threadpool_limits(limits=1):
        warm = HistGradientBoostingRegressor(**params, warm_start=True).fit(x, keys.actual_rul)
        warm.set_params(max_iter=8).fit(x, keys.actual_rul)
        fresh = HistGradientBoostingRegressor(**{**params, "max_iter": 8}).fit(x, keys.actual_rul)
        np.testing.assert_allclose(warm.predict(x), fresh.predict(x), rtol=0, atol=1e-12)
        model = ImprovementPredictor(prep, fresh, 30, True)
        history = frame[frame.engine_id == 2]
        p = model.predict_history(history)
        assert model.predict_history(history.assign(actual_rul=-999, failure_cycle=999)) == p


def test_unequal_inner_fold_sizes_use_population_weights():
    # A fold with one engine/error 1 and one with three engines/error 9:
    # engine-pooled MAE is 7, not the unweighted fold average 5.
    rows = []
    for engines, error in [(1, 1.), (3, 9.)]:
        record = dict(panel="native30", age=False, length=30, profile="fixture",
                      iterations=50, complexity=350)
        for partition in ["train", "valid"]:
            record.update({f"{partition}_engines": engines,
                           f"{partition}_windows": engines * 2,
                           f"{partition}_near_windows": engines})
            record.update({f"{partition}_{metric}": error for metric in
                           ["equal_engine_mae", "mae", "rmse", "near_failure_mae", "signed_error"]})
        rows.append(record)
    result = aggregate_inner(rows).iloc[0]
    assert result.valid_equal_engine_mae == 7.
    assert result.valid_mae == 7.
    assert result.valid_rmse == np.sqrt(61.)
