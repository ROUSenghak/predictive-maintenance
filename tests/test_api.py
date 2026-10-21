"""Exercise HTTP validation and inference using the real frozen model."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from threadpoolctl import threadpool_limits

from api.main import app
from fd001.artifacts import sha256
from fd001.data import COLUMNS, load_training


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def client():
    # Entering the context runs startup, including freeze verification/model load.
    with threadpool_limits(limits=4), TestClient(app) as test_client:
        yield test_client
    assert app.state.model is None


@pytest.fixture(scope="module")
def engine_history():
    frame = load_training(ROOT)
    return frame.loc[(frame.engine_id == 4) & (frame.cycle <= 70), COLUMNS]


@pytest.fixture
def payload(engine_history):
    # Each test gets fresh dictionaries so malformed requests stay isolated.
    return {"history": engine_history.to_dict(orient="records")}


def test_health_and_model_identity(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}

    response = client.get("/model-info")
    assert response.status_code == 200
    info = response.json()
    replay_info = info.pop("replay")
    assert info == {
        "dataset": "FD001",
        "representation": "mean_slope",
        "window_cycles": 30,
        "measurement_count": 17,
        "model_sha256": sha256(ROOT / "artifacts/frozen/model/predictor.joblib"),
    }
    split = json.loads((ROOT / "artifacts/frozen/split.json").read_text())
    config = json.loads((ROOT / "artifacts/frozen/config.json").read_text())
    assert replay_info['evaluation_engine_ids'] == split['evaluation']
    assert replay_info['training_engine_count'] == len(split['train'])
    assert replay_info['calibration_engine_count'] == len(split['calibration'])
    assert replay_info['warning'] == config['warning']
    assert replay_info['sensor_names'] == [name for name in app.state.model.preprocessor.features if name.startswith('sensor_')]


def test_root_opens_documentation(client):
    response = client.get("/", follow_redirects=False)
    assert response.is_redirect
    documentation = client.get(response.headers["location"])
    assert documentation.status_code == 200
    assert "text/html" in documentation.headers["content-type"]
    assert "SwaggerUIBundle" in documentation.text


@pytest.mark.parametrize("cycle", [30, 70])
def test_prediction_matches_archived_evaluation(client, payload, cycle):
    payload["history"] = payload["history"][:cycle]
    archived = pd.read_csv(ROOT / "artifacts/reliability/evaluation_predictions.csv")
    expected = archived.loc[
        (archived.engine_id == 4) & (archived.end_cycle == cycle), "prediction"
    ].item()

    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    result = response.json()
    assert set(result) == {
        "engine_id", "observed_through_cycle", "predicted_rul_cycles",
        "padded_cycles", "model_sha256",
    }
    assert result["engine_id"] == 4
    assert result["observed_through_cycle"] == cycle
    assert result["predicted_rul_cycles"] == pytest.approx(expected, rel=0, abs=1e-10)
    assert result["padded_cycles"] == 0
    assert result["model_sha256"] == client.get("/model-info").json()["model_sha256"]
    repeated = client.post("/predict", json=payload)
    assert repeated.status_code == 200
    assert repeated.json() == result


INVALID_CASES = [
    "missing_history", "empty_history", "short_history", "too_long_history",
    "missing_sensor", "missing_sensor_in_one_row", "extra_measurement",
    "extra_request_field", "nonnumeric_sensor", "null_sensor",
    "nan_sensor", "infinite_sensor", "negative_infinite_sensor",
    "duplicate_cycle", "cycle_gap", "reversed_cycles", "history_starts_late",
    "fractional_cycle", "invalid_engine_id", "multiple_engines",
]


@pytest.mark.parametrize(("endpoint", "case"), [
    (endpoint, case) for endpoint in ["predict", "replay"] for case in INVALID_CASES
    if not (endpoint == "replay" and case == "short_history")
])
def test_invalid_history_returns_422(client, payload, endpoint, case):
    rows = payload["history"]
    if case == "missing_history":
        payload = {}
    elif case == "empty_history":
        payload["history"] = []
    elif case == "short_history":
        payload["history"] = rows[:29]
    elif case == "too_long_history":
        payload["history"] = [rows[0]] * 10001
    elif case == "missing_sensor":
        for row in rows:
            del row["sensor_1"]
    elif case == "missing_sensor_in_one_row":
        del rows[5]["sensor_1"]
    elif case == "extra_measurement":
        rows[0]["actual_rul"] = 100
    elif case == "extra_request_field":
        payload["actual_rul"] = 100
    elif case in {"nonnumeric_sensor", "null_sensor", "nan_sensor",
                  "infinite_sensor", "negative_infinite_sensor"}:
        # Strings for nonfinite numbers keep the request itself valid JSON.
        rows[5]["sensor_1"] = {
            "nonnumeric_sensor": "broken", "null_sensor": None,
            "nan_sensor": "NaN", "infinite_sensor": "Infinity",
            "negative_infinite_sensor": "-Infinity",
        }[case]
    elif case == "duplicate_cycle":
        rows[5]["cycle"] = rows[4]["cycle"]
    elif case == "cycle_gap":
        del rows[5]
    elif case == "reversed_cycles":
        rows.reverse()
    elif case == "history_starts_late":
        payload["history"] = rows[10:]
    elif case == "fractional_cycle":
        rows[5]["cycle"] = 6.5
    elif case == "invalid_engine_id":
        for row in rows:
            row["engine_id"] = 0
    elif case == "multiple_engines":
        # Both histories are structurally valid; prediction must reject a batch.
        payload["history"] = rows[:30] + [dict(row, engine_id=5) for row in rows[:30]]

    if endpoint == "replay":
        payload["sensor"] = "sensor_11"
    response = client.post(f"/{endpoint}", json=payload)
    assert response.status_code == 422, response.text
    assert response.json()["detail"]
    assert "predicted_rul_cycles" not in response.json()


def test_malformed_json_returns_422(client):
    response = client.post(
        "/predict", content='{"history":', headers={"Content-Type": "application/json"}
    )
    assert response.status_code == 422
    assert response.json()["detail"]


@pytest.mark.parametrize("cycle", [1, 29, 30, 70, None])
def test_replay_matches_frozen_results(client, cycle):
    raw = load_training(ROOT)
    engine = raw.loc[raw.engine_id == 4, COLUMNS]
    endpoint = cycle or len(engine)
    history = engine.iloc[:endpoint]
    response = client.post('/replay', json={
        'history': history.to_dict(orient='records'), 'sensor': 'sensor_11',
    })
    assert response.status_code == 200, response.text
    result = response.json()
    assert result['engine_id'] == 4
    assert result['observed_through_cycle'] == endpoint
    assert result['model_sha256'] == client.get('/model-info').json()['model_sha256']
    assert result['sensor'] == 'sensor_11'
    assert result['padded_cycles'] == max(0, 30 - endpoint)
    assert [p['cycle'] for p in result['sensor_history']] == list(range(1, endpoint + 1))
    prep = app.state.model.preprocessor
    expected_sensor = prep.transform(history)[:, prep.features.index('sensor_11')]
    np.testing.assert_allclose([p['value'] for p in result['sensor_history']], expected_sensor, rtol=0, atol=0)
    if endpoint < 30:
        assert result['prediction_history'] == []
        assert result['warning_active'] is False
        expected, _ = app.state.model.predict_history(history)
        assert result['predicted_rul_cycles'] == pytest.approx(expected, abs=1e-10, rel=0)
    else:
        archived = pd.read_csv(ROOT / 'artifacts/reliability/replay_predictions.csv')
        expected = archived.loc[(archived.engine_id == 4) & (archived.end_cycle <= endpoint)]
        assert [p['cycle'] for p in result['prediction_history']] == list(range(30, endpoint + 1))
        np.testing.assert_allclose([p['prediction'] for p in result['prediction_history']], expected.prediction, rtol=0, atol=1e-10)
        assert [p['warning'] for p in result['prediction_history']] == expected.warning.tolist()
        assert result['warning_active'] == bool(expected.warning.iloc[-1])
        prediction = client.post('/predict', json={'history': history.to_dict(orient='records')}).json()
        assert result['predicted_rul_cycles'] == pytest.approx(prediction['predicted_rul_cycles'], abs=1e-10, rel=0)
        if cycle is None:
            assert result['warning_active'] is True
            states = [p['warning'] for p in result['prediction_history']]
            assert all(states[states.index(True):])


@pytest.mark.parametrize('sensor', ['sensor_1', 'sensor_999', 'setting_1', None])
def test_replay_rejects_unsupported_sensor(client, payload, sensor):
    response = client.post('/replay', json={**payload, 'sensor': sensor})
    assert response.status_code == 422


def test_replay_requires_sensor(client, payload):
    assert client.post('/replay', json=payload).status_code == 422


def test_replay_is_causal_and_sensor_selection_does_not_change_predictions(client, engine_history):
    history = engine_history.to_dict(orient='records')
    early = client.post('/replay', json={'history': history[:30], 'sensor': 'sensor_11'}).json()
    # Change observations after cycle 30; the prediction for cycle 30 must be unchanged.
    for row in history[30:]:
        row['sensor_11'] += 100
    later = client.post('/replay', json={'history': history, 'sensor': 'sensor_11'}).json()
    assert later['prediction_history'][0] == early['prediction_history'][0]
    alternate = client.post('/replay', json={'history': history, 'sensor': 'sensor_2'}).json()
    assert alternate['prediction_history'] == later['prediction_history']
    assert alternate['sensor_history'] != later['sensor_history']
