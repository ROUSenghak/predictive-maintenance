"""Check running services against archived evidence; stdlib only, no model load.

Run from any directory with Python 3.10+ after starting the services. Add
--check-compose to also execute the actual replay client inside the UI container
and verify container users and packaging boundaries.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
# Raw C-MAPSS file schema; independent of pandas/model imports by design.
COLUMNS = ["engine_id", "cycle"] + [f"setting_{i}" for i in range(1, 4)] + [
    f"sensor_{i}" for i in range(1, 22)
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def equal_prediction(actual, expected, label):
    require(
        isinstance(actual, (int, float)) and not isinstance(actual, bool)
        and math.isfinite(actual)
        and math.isclose(actual, float(expected), rel_tol=0, abs_tol=1e-10),
        f"{label}: prediction differs from the archive ({actual!r} vs {expected!r})",
    )


def request(base_url, path, payload=None, expected_status=200, text=False):
    data = None if payload is None else json.dumps(payload, allow_nan=False).encode()
    req = Request(
        f"{base_url.rstrip('/')}/{path.lstrip('/')}", data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
    )
    try:
        with urlopen(req, timeout=30) as response:
            status, body = response.status, response.read()
    except HTTPError as error:
        status, body = error.code, error.read()
    require(status == expected_status, f"{path}: expected HTTP {expected_status}, got {status}")
    return body.decode().strip() if text else json.loads(body)


def evidence(root):
    """Read engine 4 and its independent archived predictions, never fit a model."""
    frozen = root / "artifacts/frozen"
    freeze = json.loads((frozen / "freeze.json").read_text())
    for relative, expected in freeze["frozen_artifacts_sha256"].items():
        require(hashlib.sha256((frozen / relative).read_bytes()).hexdigest() == expected,
                f"Frozen artifact changed: {relative}")
    for relative, expected in freeze["code_sha256"].items():
        require(hashlib.sha256((root / relative).read_bytes()).hexdigest() == expected,
                f"Frozen source changed: {relative}")
    with (root / "data/raw/cmapss_data/train_FD001.txt").open() as source:
        history = []
        for line in source:
            values = line.split()
            if values and int(values[0]) == 4:
                require(len(values) == len(COLUMNS), "Invalid raw measurement schema")
                row = dict(zip(COLUMNS, map(float, values)))
                row.update(engine_id=4, cycle=int(row["cycle"]))
                history.append(row)
    require([row["cycle"] for row in history] == list(range(1, len(history) + 1))
            and len(history) >= 70, "Engine 4 history is incomplete or out of order")
    with (root / "artifacts/reliability/replay_predictions.csv").open() as source:
        archived = {int(row["end_cycle"]): row for row in csv.DictReader(source)
                    if int(row["engine_id"]) == 4}
    require(sorted(archived) == list(range(30, len(history) + 1)),
            "Archived engine 4 prediction history is incomplete")
    return history, archived, freeze["frozen_artifacts_sha256"]["model/predictor.joblib"]


def verify_replay(result, cycle, archived, model_hash):
    require(result["engine_id"] == 4 and result["observed_through_cycle"] == cycle,
            "Replay engine/cycle alignment changed")
    require(result["model_sha256"] == model_hash, "Replay model hash changed")
    require(result["sensor"] == "sensor_11", "Replay sensor identity changed")
    require(result["padded_cycles"] == max(0, 30 - cycle), "Padding policy changed")
    require([p["cycle"] for p in result["sensor_history"]] == list(range(1, cycle + 1)),
            "Sensor history is missing observations or exposes future cycles")
    require(all(math.isfinite(p["value"]) for p in result["sensor_history"]),
            "Nonfinite sensor values")
    points = result["prediction_history"]
    require([p["cycle"] for p in points] == list(range(30, cycle + 1)),
            "Prediction history is missing observations or exposes future cycles")
    if cycle < 30:
        require(result["warning_active"] is False, "Warning activated before real history")
        require(math.isfinite(result["predicted_rul_cycles"]), "Nonfinite padded prediction")
        return
    for point in points:
        expected = archived[point["cycle"]]
        equal_prediction(point["prediction"], expected["prediction"], f"Cycle {point['cycle']}")
        require(point["warning"] is (expected["warning"] == "True"), "Warning history changed")
    equal_prediction(result["predicted_rul_cycles"], archived[cycle]["prediction"], "Replay endpoint")
    require(result["warning_active"] is (archived[cycle]["warning"] == "True"),
            "Endpoint warning state changed")


# This runs in the UI image with its own code and baked-in data. The host checks
# the response against evidence that is intentionally absent from that image.
UI_PROBE = """
import json, os
from pathlib import Path
from app.api_client import ReplayClient
from fd001.data import COLUMNS, load_training
assert os.getuid() != 0, 'UI runs as root'
assert not Path('/app/artifacts').exists(), 'UI contains model/research artifacts'
client = ReplayClient()
assert client.base_url == 'http://api:8000', 'Unexpected Compose API address'
metadata = client.model_info()
raw = load_training()
rows = raw.loc[(raw.engine_id == 4) & (raw.cycle <= 70), COLUMNS].to_dict(orient='records')
print(json.dumps(client.replay(rows, 'sensor_11', metadata)))
"""

API_PROBE = """
import os
from pathlib import Path
from fd001.inference_runtime import verify_inference_bundle
assert os.getuid() != 0, 'API runs as root'
assert not Path('/app/data').exists(), 'API contains replay data'
verify_inference_bundle(Path('/app'), Path('/app/artifacts/frozen'))
print('Non-root API and frozen bundle verified')
"""

UI_APP_PROBE = """
from streamlit.testing.v1 import AppTest
app = AppTest.from_file('/app/app/streamlit_app.py', default_timeout=30).run()
assert not app.exception and not app.error, 'Initial UI run failed'
assert not app.toggle[0].value, 'Retrospective mode must default off'
for cycle in [1, 29, 30, 70, int(app.slider[0].max)]:
    app.slider[0].set_value(cycle).run()
    assert not app.exception and not app.error, f'UI failed at cycle {cycle}'
    assert not any(m.label == 'Actual remaining life' for m in app.metric)
prediction = next(m.value for m in app.metric if m.label == 'Predicted remaining life')
assert any(m.value == 'Warning active' for m in app.metric)
app.toggle[0].set_value(True).run()
assert not app.exception and not app.error
assert any(m.label == 'Actual remaining life' and m.value == '0 cycles' for m in app.metric)
assert next(m.value for m in app.metric if m.label == 'Predicted remaining life') == prediction
app.selectbox[1].select('sensor_2').run()
assert next(m.value for m in app.metric if m.label == 'Predicted remaining life') == prediction
app.selectbox[0].select(7).run()
assert not app.exception and not app.error
print('PASS: Streamlit AppTest with real API across cycles, sensors, engines, and evaluation modes')
"""


def compose_probe(root, service, code):
    completed = subprocess.run(
        ["docker", "compose", "exec", "-T", service, "python", "-c", code],
        cwd=root, capture_output=True, text=True, timeout=180,
    )
    require(completed.returncode == 0,
            f"{service} container probe failed: {completed.stderr.strip()}")
    return completed.stdout


def run_checks(api_url, ui_url, root=ROOT, check_compose=False):
    history, archived, model_hash = evidence(root)
    require(request(api_url, "health") == {"status": "ok"}, "API is not healthy")
    info = request(api_url, "model-info")
    require(
        (info["dataset"], info["representation"], info["window_cycles"],
         info["measurement_count"], info["model_sha256"])
        == ("FD001", "mean_slope", 30, 17, model_hash),
        "API model identity differs from the frozen procedure",
    )
    require(4 in info["replay"]["evaluation_engine_ids"], "Engine 4 is not a replay engine")
    require(request(ui_url, "_stcore/health", text=True) == "ok", "Streamlit is not healthy")
    for cycle in [1, 29, 30, 70, len(history)]:
        rows = history[:cycle]
        replay = request(api_url, "replay", {"history": rows, "sensor": "sensor_11"})
        verify_replay(replay, cycle, archived, model_hash)
        if cycle >= 30:
            result = request(api_url, "predict", {"history": rows})
            require(result["engine_id"] == 4 and result["observed_through_cycle"] == cycle
                    and result["model_sha256"] == model_hash and result["padded_cycles"] == 0,
                    "Prediction identity/padding differs")
            equal_prediction(result["predicted_rul_cycles"], archived[cycle]["prediction"],
                             f"/predict cycle {cycle}")
        if cycle == 70:
            alternate = request(api_url, "replay", {"history": rows, "sensor": "sensor_2"})
            for key in ["predicted_rul_cycles", "prediction_history", "warning_active"]:
                require(alternate[key] == replay[key], f"Sensor selection changed {key}")
    require(replay["warning_active"] is True, "Final-cycle warning did not latch")
    invalid = [dict(row) for row in history[:70]]
    invalid[0]["actual_rul"] = 188
    for path, extra in [("predict", {}), ("replay", {"sensor": "sensor_11"})]:
        for rows in [[], invalid, history[1:70]]:
            response = request(api_url, path, {"history": rows, **extra}, expected_status=422)
            require(bool(response.get("detail")), f"{path}: validation error has no detail")
    print("PASS: health, model identity, archived predictions, causal histories, warnings, and HTTP validation")
    if check_compose:
        verify_replay(json.loads(compose_probe(root, "ui", UI_PROBE)), 70, archived, model_hash)
        print(compose_probe(root, "api", API_PROBE).strip())
        print("PASS: UI-to-API networking, real ReplayClient, non-root users, and packaging boundaries")
        print(compose_probe(root, "ui", UI_APP_PROBE).strip())
    else:
        print("NOT CHECKED: container networking/users/packaging (add --check-compose)")
    print("Browser rendering requires a separate visual review; HTTP health alone does not verify the UI.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-url", default="http://127.0.0.1:8000")
    parser.add_argument("--ui-url", default="http://127.0.0.1:8501")
    parser.add_argument("--check-compose", action="store_true")
    args = parser.parse_args()
    try:
        run_checks(args.api_url, args.ui_url, check_compose=args.check_compose)
    except (OSError, URLError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
