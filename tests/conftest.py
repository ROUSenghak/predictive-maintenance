"""Controlled HTTP responses for client and Streamlit tests."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

import pytest
import requests

from fd001.inference_runtime import prepare_model_import


# The frozen deployment model is sklearn-based.  This keeps its historical
# pickle class importable on systems where the optional training package
# PyTorch is unavailable.
prepare_model_import("mean_slope")


@pytest.fixture
def replay_http(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    folder = root / 'artifacts/frozen'
    config = json.loads((folder / 'config.json').read_text())
    split = json.loads((folder / 'split.json').read_text())
    prep = json.loads((folder / 'model/preprocessing.json').read_text())
    freeze = json.loads((folder / 'freeze.json').read_text())
    metadata = {
        'dataset': 'FD001', 'representation': 'mean_slope', 'window_cycles': 30,
        'measurement_count': len(prep['features']),
        'model_sha256': freeze['frozen_artifacts_sha256']['model/predictor.joblib'],
        'replay': {
            'sensor_names': [s for s in prep['features'] if s.startswith('sensor_')],
            'evaluation_engine_ids': split['evaluation'],
            'training_engine_count': len(split['train']),
            'calibration_engine_count': len(split['calibration']),
            'warning': config['warning'],
        },
    }
    state = SimpleNamespace(metadata=metadata, calls=[], failure=None, corrupt=None)

    def request(method, url, **kwargs):
        path = urlsplit(url).path.rsplit('/', 1)[-1]
        state.calls.append((method, url, deepcopy(kwargs)))
        assert kwargs['timeout'] == (3, 30)
        if state.failure and state.failure[0] == path:
            error = state.failure[1]
            if isinstance(error, Exception):
                raise error
            response = requests.Response()
            response.status_code = error if isinstance(error, int) else 200
            response._content = b'not JSON' if error == 'malformed' else b'{"detail":"test error"}'
            return response
        if path == 'model-info':
            assert method == 'GET'
            result = deepcopy(state.metadata)
        else:
            assert path == 'replay' and method == 'POST'
            payload = kwargs['json']
            rows = payload['history']
            endpoint = int(rows[-1]['cycle'])
            result = {
                'engine_id': int(rows[0]['engine_id']), 'observed_through_cycle': endpoint,
                'predicted_rul_cycles': float(130 - endpoint), 'padded_cycles': max(0, 30 - endpoint),
                'model_sha256': metadata['model_sha256'], 'warning_active': endpoint >= 102,
                'sensor': payload['sensor'],
                'prediction_history': [
                    {'cycle': cycle, 'prediction': float(130 - cycle), 'warning': cycle >= 102}
                    for cycle in range(30, endpoint + 1)
                ],
                'sensor_history': [{'cycle': cycle, 'value': cycle / 10} for cycle in range(1, endpoint + 1)],
            }
            if state.corrupt:
                state.corrupt(result)
        response = requests.Response()
        response.status_code = 200
        response._content = json.dumps(result).encode()
        return response

    monkeypatch.setattr(requests, 'request', request)
    return state
