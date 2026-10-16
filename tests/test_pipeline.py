from pathlib import Path
import hashlib
import json
import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from fd001.data import COLUMNS, MEASUREMENTS, validate_measurements, load_training
from fd001.splitting import engine_folds, assert_disjoint
from fd001.preprocessing import Preprocessor
from fd001.features import make_windows, represent, summaries, shuffle_earlier
from fd001.evaluation import metrics, nasa_score
from fd001.models import FittedPredictor


def fixture():
    rows = []
    for engine in [1, 2]:
        for t in range(1, 36):
            rows.append([engine, t] + [float(j + t*(j%3-1) + engine) for j in range(24)])
    f = pd.DataFrame(rows, columns=COLUMNS)
    f["actual_rul"] = 35-f.cycle
    return f


def test_partitions_and_training_scaler():
    f = fixture()
    p = Preprocessor.fit(f[f.engine_id == 1], [1])
    assert p.fit_engines == [1] and p.fit_rows == 35
    np.testing.assert_allclose(p.scaler.mean_, f[f.engine_id == 1][p.features].mean())
    with pytest.raises(ValueError): Preprocessor.fit(f, [1])
    with pytest.raises(ValueError): assert_disjoint([1, 2], [2, 3])
    folds = engine_folds(np.arange(1, 101))
    assert sorted(e for fold in folds for e in fold["outer_valid"]) == list(range(1, 101))
    for fold in folds: assert_disjoint(fold["inner_train"], fold["inner_valid"], fold["outer_valid"])


@pytest.mark.parametrize("corruption", ["duplicate", "gap", "nan", "order"])
def test_bad_measurements_rejected(corruption):
    f = fixture()
    if corruption == "duplicate": f = pd.concat([f, f.iloc[:1]])
    if corruption == "gap": f = f.drop(index=5)
    if corruption == "nan": f.loc[5, "sensor_2"] = np.nan
    if corruption == "order": f = f.iloc[::-1]
    with pytest.raises(ValueError): validate_measurements(f)


def test_windows_alignment_and_future_invariance():
    f = fixture()
    p = Preprocessor.fit(f[f.engine_id == 1], [1])
    x, k = make_windows(f, p)
    assert len(x) == 12
    for window, key in zip(x, k.itertuples()):
        expected = f[(f.engine_id == key.engine_id) & f.cycle.between(key.end_cycle-29, key.end_cycle)]
        np.testing.assert_array_equal(window, p.transform(expected))
        assert key.actual_rul == 35-key.end_cycle
    changed = f.copy()
    changed.loc[changed.cycle > 30, MEASUREMENTS] += 100000
    changed.actual_rul = 12345
    later, _ = make_windows(changed, p)
    np.testing.assert_array_equal(x[[0, 6]], later[[0, 6]])


def test_short_history_policy():
    f = fixture()
    p = Preprocessor.fit(f[f.engine_id == 1], [1])
    short = f[(f.engine_id == 2) & (f.cycle <= 5)]
    x, k = make_windows(short, p, endpoints_only=True)
    assert x.shape == (1, 30, len(p.features)) and k.padded_cycles.iloc[0] == 25
    np.testing.assert_array_equal(x[0, :26], np.repeat(p.transform(short)[:1], 26, axis=0))
    with pytest.raises(ValueError): make_windows(short, p)


def test_summary_arithmetic_and_shuffle():
    t = np.arange(30.)
    x = np.stack([np.column_stack([3+2*t, 7+4*t, np.full(30, 4.)])]*4)
    s = summaries(x)
    np.testing.assert_allclose(s["slope"], np.tile([2., 4., 0.], (4, 1)))
    shuffled = shuffle_earlier(x, 3042)
    np.testing.assert_array_equal(shuffled[:, -1], x[:, -1])
    np.testing.assert_allclose(shuffled[:, :, 1], 2*shuffled[:, :, 0]+1)
    for stat in ["mean", "std"]: np.testing.assert_allclose(s[stat], summaries(shuffled)[stat])
    assert not np.allclose(s["slope"], summaries(shuffled)["slope"])
    np.testing.assert_array_equal(represent(x, "flattened").reshape(x.shape), x)


def test_metric_weighting_and_nasa_sign():
    f = pd.DataFrame({"engine_id": [1, 1, 1, 2], "actual_rul": [0., 0., 0., 0.], "prediction": [1., 1., 1., 9.]})
    m = metrics(f)
    assert m["mae"] == 3. and m["equal_engine_mae"] == 5.
    assert m["rmse"] == np.sqrt(21.)
    assert nasa_score([100., 100., 100.], [87., 110., 100.]) == pytest.approx(2*np.expm1(1))
    assert nasa_score([100.], [110.]) > nasa_score([100.], [90.])


def test_fitted_predictor_reload_and_label_exclusion(tmp_path):
    f = fixture()
    p = Preprocessor.fit(f[f.engine_id == 1], [1])
    x, k = make_windows(f[f.engine_id == 1], p)
    with threadpool_limits(limits=1):
        est = HistGradientBoostingRegressor(max_iter=3, min_samples_leaf=2, early_stopping=False).fit(represent(x, "mean_slope"), k.actual_rul)
        predictor = FittedPredictor(p, est, "mean_slope", "smoke")
        history = f[f.engine_id == 2]
        expected = predictor.predict_history(history)[0]
        history = history.assign(actual_rul=-99999, failure_cycle=99999)
        assert predictor.predict_history(history)[0] == expected
        joblib.dump(predictor, tmp_path/'model.joblib')
        assert joblib.load(tmp_path/'model.joblib').predict_history(history)[0] == expected


def test_originals_and_real_data():
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root/'provenance/original-audit-manifest.json').read_text())
    for name, expected in manifest['original_notebooks_sha256'].items():
        assert hashlib.sha256((root/name).read_bytes()).hexdigest() == expected
    raw = load_training(root)
    assert (raw.groupby('engine_id').tail(1).actual_rul == 0).all()
    assert int((raw.groupby('engine_id').size()-29).sum()) == 17731
