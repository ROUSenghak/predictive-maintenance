from pathlib import Path

import joblib
import pytest
import requests
from streamlit.testing.v1 import AppTest

from fd001.data import COLUMNS


ROOT = Path(__file__).resolve().parents[1]


def open_app():
    return AppTest.from_file(str(ROOT / 'app/streamlit_app.py'), default_timeout=30).run()


def test_replay_app_and_short_history(replay_http, monkeypatch):
    def forbidden_model_load(*args, **kwargs):
        raise AssertionError('Streamlit must not load a model')
    monkeypatch.setattr(joblib, 'load', forbidden_model_load)
    app = open_app()
    assert not app.exception and not app.error
    assert app.selectbox[1].value == 'sensor_11'
    assert any(m.label == 'Predicted remaining life' and m.value == '30.0 cycles' for m in app.metric)
    assert len(app.get('vega_lite_chart')) == 2
    for cycle in [1, 29, 30, 70]:
        app.slider[0].set_value(cycle).run()
        assert not app.exception and not app.error
        request = replay_http.calls[-1][2]['json']
        assert len(request['history']) == cycle
        assert all(set(row) == set(COLUMNS) for row in request['history'])
        assert request['history'][-1]['cycle'] == cycle
        if cycle < 30:
            assert any(m.value == 'Insufficient history' for m in app.metric)
            assert any('repetitions' in item.value for item in app.info)
            assert len(app.get('vega_lite_chart')) == 1
        else:
            assert len(app.get('vega_lite_chart')) == 2
    app.selectbox[1].select('sensor_2').run()
    assert replay_http.calls[-1][2]['json']['sensor'] == 'sensor_2'
    app.checkbox[0].check().run()
    assert not app.exception
    app.slider[0].set_value(int(app.slider[0].max)).run()
    assert not app.exception and not app.error
    assert any(m.value == 'Warning active' for m in app.metric)
    assert any('True remaining life' in item.value and '**0 cycles**' in item.value for item in app.markdown)
    assert sum(call[0] == 'GET' for call in replay_http.calls) == sum(call[0] == 'POST' for call in replay_http.calls)


@pytest.mark.parametrize(('path', 'failure', 'message'), [
    ('model-info', requests.ConnectionError(), 'Cannot connect'),
    ('replay', requests.ConnectionError(), 'Cannot connect'),
    ('replay', requests.Timeout(), 'timed out'),
    ('replay', 422, 'rejected'),
    ('replay', 500, 'HTTP 500'),
    ('replay', 'malformed', 'malformed JSON'),
])
def test_api_failure_clears_predictions_and_retry_recovers(replay_http, path, failure, message):
    app = open_app()
    assert app.metric and not app.exception
    replay_http.failure = (path, failure)
    app.run()
    assert not app.exception
    assert message in app.error[0].value
    assert not app.metric
    assert not app.get('vega_lite_chart')
    assert app.button[0].label == 'Retry'
    replay_http.failure = None
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert app.metric


def test_mismatched_response_is_not_displayed(replay_http):
    replay_http.corrupt = lambda result: result.update(model_sha256='0' * 64)
    app = open_app()
    assert not app.exception and not app.metric
    assert 'different model' in app.error[0].value
    replay_http.corrupt = None
    app.button[0].click().run()
    assert not app.exception and not app.error and app.metric


def test_invalid_metadata_is_handled(replay_http):
    del replay_http.metadata['replay']
    app = open_app()
    assert not app.exception and not app.metric
    assert 'metadata' in app.error[0].value
