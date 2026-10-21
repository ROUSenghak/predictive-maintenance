"""Exercise HTTP validation and inference using the real frozen model."""
from pathlib import Path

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
    assert response.json() == {
        "dataset": "FD001",
        "representation": "mean_slope",
        "window_cycles": 30,
        "measurement_count": 17,
        "model_sha256": sha256(ROOT / "artifacts/frozen/model/predictor.joblib"),
    }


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


@pytest.mark.parametrize("case", [
    "missing_history", "empty_history", "short_history", "too_long_history",
    "missing_sensor", "missing_sensor_in_one_row", "extra_measurement",
    "extra_request_field", "nonnumeric_sensor", "null_sensor",
    "nan_sensor", "infinite_sensor", "negative_infinite_sensor",
    "duplicate_cycle", "cycle_gap", "reversed_cycles", "history_starts_late",
    "fractional_cycle", "invalid_engine_id", "multiple_engines",
])
def test_invalid_history_returns_422(client, payload, case):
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

    response = client.post("/predict", json=payload)
    assert response.status_code == 422, response.text
    assert response.json()["detail"]
    assert "predicted_rul_cycles" not in response.json()


def test_malformed_json_returns_422(client):
    response = client.post(
        "/predict", content='{"history":', headers={"Content-Type": "application/json"}
    )
    assert response.status_code == 422
    assert response.json()["detail"]
