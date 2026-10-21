import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from fd001.artifacts import sha256
from fd001.data import COLUMNS, MEASUREMENTS
from fd001.preprocessing import Preprocessor
from fd001.replication import (
    ReplicationPredictor, decision_record, feature_table, forbid_official_files,
    independent_scores, replication_folds, run, validate_config, verify_prediction_population,
)

ROOT = Path(__file__).resolve().parents[1]


def config():
    return json.loads((ROOT / 'configs/fd003_replication.json').read_text())


def fixture():
    # Engine 2's shift exposes accidental fitting on validation measurements.
    rows = [[engine, cycle] + [float(j + cycle * (j % 3 - 1) + engine * 100) for j in range(24)]
            for engine in [1, 2] for cycle in range(1, 101)]
    return pd.DataFrame(rows, columns=COLUMNS).assign(actual_rul=lambda f: 100 - f.cycle)


def test_folds_and_preprocessing_boundaries():
    folds = replication_folds(np.arange(1, 101))
    assert sorted(e for f in folds for e in f['valid']) == list(range(1, 101))
    for fold in folds:
        assert len(fold['train']) == 80 and len(fold['valid']) == 20
        assert not set(fold['train']) & set(fold['valid'])
    frame = fixture()
    training = frame[frame.engine_id == 1]
    prep = Preprocessor.fit(training, [1])
    np.testing.assert_allclose(prep.scaler.mean_, training[prep.features].mean())
    assert prep.fit_engines == [1] and prep.fit_rows == 100
    assert len(prep.features) != 17  # No hardcoded FD001 feature count.
    with pytest.raises(ValueError):
        Preprocessor.fit(frame, [1])


def test_matching_population_causality_and_model_reload(tmp_path):
    frame = fixture()
    prep = Preprocessor.fit(frame[frame.engine_id == 1], [1])
    reference = None
    with threadpool_limits(limits=1):
        for length in [30, 50]:
            values, keys = feature_table(frame, prep, length)
            assert values.shape == (62, 2 * len(prep.features))
            assert not keys.padded_cycles.any()
            if reference is not None:
                pd.testing.assert_frame_equal(keys, reference)
            reference = keys
            altered = frame.assign(actual_rul=-999, failure_cycle=999)
            altered.loc[altered.cycle > 70, MEASUREMENTS] += 1e6
            alternative, _ = feature_table(altered, prep, length)
            np.testing.assert_array_equal(values[[0, 31]], alternative[[0, 31]])
            estimator = HistGradientBoostingRegressor(max_iter=3, min_samples_leaf=2,
                                                      early_stopping=False, random_state=42).fit(values, keys.actual_rul)
            predictor = ReplicationPredictor(prep, estimator, length)
            path = tmp_path / f'{length}.joblib'
            joblib.dump(predictor, path)
            restored = joblib.load(path)
            history = frame[frame.engine_id == 2].iloc[:70]
            assert restored.predict_history(history) == predictor.predict_history(history.assign(actual_rul=-999))
            with pytest.raises(ValueError):
                restored.predict_history(history.iloc[:length - 1])


def test_official_file_guard_blocks_readers_and_releases(tmp_path):
    official = tmp_path / 'test_FD003.txt'
    official.write_text('1 2 3\n')
    labels = tmp_path / 'RUL_FD003.txt'
    labels.write_text('20\n')
    with forbid_official_files():
        for reader in [lambda: official.read_bytes(), lambda: np.loadtxt(labels),
                       lambda: os.open(official, os.O_RDONLY)]:
            with pytest.raises(PermissionError, match='Official test access forbidden'):
                reader()
    assert official.read_text() == '1 2 3\n'


def test_config_and_overwrite_protection(tmp_path):
    altered = {**config(), 'training_file': 'data/raw/cmapss_data/test_FD003.txt'}
    with pytest.raises(ValueError, match='training_file'):
        validate_config(altered)
    marker = tmp_path / 'keep.txt'
    marker.write_text('unchanged')
    with pytest.raises(FileExistsError):
        run(ROOT, tmp_path, config(), diagnostic=True)
    assert marker.read_text() == 'unchanged'


def test_population_and_independent_metric_arithmetic():
    frame = fixture()
    keys = frame[frame.cycle >= 70][['engine_id', 'cycle', 'actual_rul']].rename(columns={'cycle': 'end_cycle'})
    keys['prediction'] = keys.actual_rul + np.where(keys.engine_id.eq(1), 1., -3.)
    keys['fold'] = keys.engine_id
    predictions = pd.concat([keys.assign(model=name) for name in ['history_30', 'history_50']], ignore_index=True)
    folds = [dict(fold=1, train=[2], valid=[1]), dict(fold=2, train=[1], valid=[2])]
    assert verify_prediction_population(predictions, frame, folds) == 62
    scores = independent_scores(keys)
    assert scores['mae'] == scores['equal_engine_mae'] == scores['near_failure_mae'] == 2
    assert scores['rmse'] == np.sqrt(5) and scores['signed_error'] == -1
    with pytest.raises(AssertionError):
        verify_prediction_population(pd.concat([predictions, predictions.iloc[:1]]), frame, folds)


@pytest.mark.parametrize('delta,upper,near,diagnostic,support', [
    (-1., -.1, .5, False, True), (-1., .1, 0., False, False),
    (-1., -.1, .51, False, False), (.1, .2, 0., False, False),
    (-1., -.1, 0., True, False),
])
def test_decision_requires_all_criteria(delta, upper, near, diagnostic, support):
    summary = pd.DataFrame([dict(model='history_30', equal_engine_mae=20., near_failure_mae=4.),
                            dict(model='history_50', equal_engine_mae=20. + delta, near_failure_mae=4. + near)])
    intervals = pd.DataFrame([dict(ci_lower=-2., ci_upper=upper, engines_improved=70, engines=100)])
    folds = summary.assign(fold=1)
    assert decision_record(summary, intervals, folds, diagnostic)['support'] is support


def test_failed_run_remains_failed_and_guard_active(tmp_path, monkeypatch):
    import fd001.replication as replication

    def forbidden_loader(*args):
        return (ROOT / 'data/raw/cmapss_data/RUL_FD003.txt').read_text()

    monkeypatch.setattr(replication, 'load_replication_training', forbidden_loader)
    destination = tmp_path / 'failed'
    with pytest.raises(PermissionError):
        run(ROOT, destination, config(), diagnostic=True)
    record = json.loads((destination / 'manifest.json').read_text())
    assert record['status'] == 'failed' and record['official_test_read'] is False
    assert record['dataset'] == 'FD003'
    assert record['training_sha256'] == sha256(ROOT / 'data/raw/cmapss_data/train_FD003.txt')
    assert record['protocol_sha256'] == sha256(destination / 'protocol.json')
