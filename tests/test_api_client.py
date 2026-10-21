import pytest

from app.api_client import APIError, ReplayClient
from fd001.data import COLUMNS


@pytest.fixture
def history():
    return [dict(zip(COLUMNS, [4, cycle] + [1.] * 24)) for cycle in range(1, 71)]


def test_client_defaults_and_configured_base_url(replay_http, monkeypatch, history):
    monkeypatch.delenv('PREDICTIVE_MAINTENANCE_API_URL', raising=False)
    assert ReplayClient().base_url == 'http://127.0.0.1:8000'
    monkeypatch.setenv('PREDICTIVE_MAINTENANCE_API_URL', 'http://localhost:9123/api/')
    client = ReplayClient()
    metadata = client.model_info()
    result = client.replay(history, 'sensor_11', metadata)
    assert result['engine_id'] == 4 and result['observed_through_cycle'] == 70
    assert replay_http.calls[0][1] == 'http://localhost:9123/api/model-info'
    assert replay_http.calls[1][1] == 'http://localhost:9123/api/replay'


@pytest.mark.parametrize('corruption', [
    'engine', 'endpoint', 'hash', 'sensor', 'missing_field', 'nan',
    'missing_prediction', 'missing_sensor_point', 'padding', 'last_prediction', 'last_warning',
])
def test_client_rejects_incompatible_replay(replay_http, history, corruption):
    def corrupt(result):
        if corruption == 'engine': result['engine_id'] = 5
        elif corruption == 'endpoint': result['observed_through_cycle'] = 71
        elif corruption == 'hash': result['model_sha256'] = '0' * 64
        elif corruption == 'sensor': result['sensor'] = 'sensor_2'
        elif corruption == 'missing_field': del result['predicted_rul_cycles']
        elif corruption == 'nan': result['sensor_history'][0]['value'] = float('nan')
        elif corruption == 'missing_prediction': result['prediction_history'].pop(0)
        elif corruption == 'missing_sensor_point': result['sensor_history'].pop(0)
        elif corruption == 'padding': result['padded_cycles'] = 1
        elif corruption == 'last_prediction': result['prediction_history'][-1]['prediction'] += 1
        elif corruption == 'last_warning': result['warning_active'] = True
    replay_http.corrupt = corrupt
    client = ReplayClient()
    with pytest.raises(APIError, match='incompatible replay'):
        client.replay(history, 'sensor_11', client.model_info())


def test_client_rejects_early_warning(replay_http, history):
    replay_http.corrupt = lambda result: result.update(warning_active=True)
    client = ReplayClient()
    with pytest.raises(APIError):
        client.replay(history[:1], 'sensor_11', client.model_info())
