"""Exercise the release checker against the real API and deliberate regressions."""
import json
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest

from api.main import app
from scripts import smoke_containers as smoke


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as client:
        yield client


@pytest.fixture
def http_bridge(client, monkeypatch):
    """Keep actual inference/validation, substituting only the HTTP transport."""
    state = SimpleNamespace(corrupt=lambda path, result: None, calls=[])

    def request(base_url, path, payload=None, expected_status=200, text=False):
        if base_url == "http://ui":
            assert path == "_stcore/health" and text
            return "ok"
        state.calls.append((path, payload))
        response = client.get('/' + path) if payload is None else client.post('/' + path, json=payload)
        assert response.status_code == expected_status
        result = response.json()
        state.corrupt(path, result)
        return result

    monkeypatch.setattr(smoke, "request", request)
    return state


def test_release_checker_uses_real_frozen_api(http_bridge, capsys):
    smoke.run_checks("http://api", "http://ui")
    output = capsys.readouterr().out
    assert "PASS: health" in output and "NOT CHECKED: container" in output
    assert any(path == "replay" and len(payload['history']) == 1
               for path, payload in http_bridge.calls)


@pytest.mark.parametrize("corruption", ["hash", "prediction", "future", "warning"])
def test_release_checker_rejects_regressions(http_bridge, corruption):
    def corrupt(path, result):
        if corruption == "hash" and path == "model-info":
            result['model_sha256'] = '0' * 64
        if path != "replay" or result.get('observed_through_cycle') != 70:
            return
        if corruption == "prediction":
            result['prediction_history'][0]['prediction'] += 1e-6
        elif corruption == "future":
            result['sensor_history'].append({'cycle': 71, 'value': 0.0})
        elif corruption == "warning":
            result['warning_active'] = not result['warning_active']
    http_bridge.corrupt = corrupt
    with pytest.raises(ValueError):
        smoke.run_checks("http://api", "http://ui")


def test_compose_checks_are_required_when_requested(http_bridge, monkeypatch, client):
    calls = []

    def probe(root, service, code):
        calls.append((service, code))
        if code == smoke.UI_PROBE:
            history, _, _ = smoke.evidence(root)
            result = client.post('/replay', json={'history': history[:70], 'sensor': 'sensor_11'})
            return json.dumps(result.json())
        return "probe passed"

    monkeypatch.setattr(smoke, "compose_probe", probe)
    smoke.run_checks("http://api", "http://ui", check_compose=True)
    assert calls == [('ui', smoke.UI_PROBE), ('api', smoke.API_PROBE), ('ui', smoke.UI_APP_PROBE)]

    def failed_probe(*args):
        raise ValueError("UI runs as root")
    monkeypatch.setattr(smoke, "compose_probe", failed_probe)
    with pytest.raises(ValueError, match="root"):
        smoke.run_checks("http://api", "http://ui", check_compose=True)


def test_prediction_tolerance_and_nonfinite_rejection():
    smoke.equal_prediction(10.0 + 1e-11, 10.0, "within tolerance")
    for value in [10.0 + 1e-8, float('nan'), float('inf'), True]:
        with pytest.raises(ValueError):
            smoke.equal_prediction(value, 10.0, "invalid prediction")
