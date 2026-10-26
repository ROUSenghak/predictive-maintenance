import json
from datetime import datetime
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from fd001.artifacts import sha256
from fd001.data import load_measurements
from fd001.features import make_windows
from fd001.inference_runtime import verify_inference_bundle
from fd001.evaluation import metrics, nasa_score

ROOT = Path(__file__).resolve().parents[1]


def test_frozen_inference_and_official_endpoint_alignment():
    frozen = ROOT/'artifacts/frozen'
    verify_inference_bundle(ROOT, frozen)
    predictor = joblib.load(frozen/'model/predictor.joblib')
    split = json.loads((frozen/'split.json').read_text())
    assert predictor.preprocessor.fit_engines == split['train']
    raw = load_measurements(ROOT/'data/raw/cmapss_data/test_FD001.txt')
    X, keys = make_windows(raw, predictor.preprocessor, endpoints_only=True)
    saved = pd.read_csv(ROOT/'artifacts/official_test/predictions.csv')
    np.testing.assert_array_equal(keys[['engine_id', 'end_cycle']], saved[['engine_id', 'end_cycle']])
    np.testing.assert_array_equal(keys.end_cycle, raw.groupby('engine_id').cycle.max())
    with threadpool_limits(limits=4):
        np.testing.assert_allclose(predictor.predict_windows(X), saved.prediction, rtol=0, atol=1e-12)
    labels = np.loadtxt(ROOT/'data/raw/cmapss_data/RUL_FD001.txt')
    np.testing.assert_array_equal(saved.actual_rul, labels[saved.engine_id.to_numpy()-1])
    result = json.loads((ROOT/'artifacts/official_test/metrics.json').read_text())
    assert abs(metrics(saved)['rmse']-result['rmse']) < 1e-12
    assert abs(nasa_score(saved.actual_rul, saved.prediction)-result['nasa_asymmetric_score_sum']) < 1e-6


def test_archived_runs_and_freeze_order():
    for name in ['temporal', 'neural', 'reliability', 'official_test']:
        folder = ROOT/'artifacts'/name
        record = json.loads((folder/'manifest.json').read_text())
        assert record['status'] == 'complete'
        for relative, expected in record['artifacts_sha256'].items():
            assert sha256(folder/relative) == expected, relative
    access = json.loads((ROOT/'artifacts/official_test/access_record.json').read_text())
    assert datetime.fromisoformat(access['frozen_utc']) < datetime.fromisoformat(access['prediction_saved_utc'])
    assert access['labels_read_after_predictions']
