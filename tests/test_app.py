from pathlib import Path
import json

import joblib
import pytest
import requests
from streamlit.testing.v1 import AppTest

from fd001.data import COLUMNS


ROOT = Path(__file__).resolve().parents[1]


def open_app():
    return AppTest.from_file(str(ROOT / 'app/streamlit_app.py'), default_timeout=30).run()


def button(app, label):
    return next(item for item in app.button if item.label == label)


def test_replay_app_and_short_history(replay_http, monkeypatch):
    def forbidden_model_load(*args, **kwargs):
        raise AssertionError('Streamlit must not load a model')
    monkeypatch.setattr(joblib, 'load', forbidden_model_load)
    app = open_app()
    assert not app.exception and not app.error
    assert app.selectbox[1].value == 'sensor_11'
    assert any(m.label == 'Predicted remaining life' and m.value == '30.0 cycles' for m in app.metric)
    assert not any(m.label in {'Actual remaining life', 'Prediction error'} for m in app.metric)
    assert app.toggle[0].label == 'Retrospective evaluation' and not app.toggle[0].value
    assert len(app.get('vega_lite_chart')) == 2
    sensor_spec, prediction_spec = [
        json.loads(chart.proto.spec) for chart in app.get('vega_lite_chart')
    ]
    assert [layer['mark']['type'] for layer in sensor_spec['layer']] == [
        'rect', 'line', 'point',
    ]
    assert sensor_spec['layer'][0]['encoding']['x']['field'] == 'Window start'
    assert sensor_spec['layer'][0]['encoding']['x2']['field'] == 'Window end'
    assert [layer['mark']['type'] for layer in prediction_spec['layer']] == [
        'line', 'point', 'rule', 'text',
    ]
    assert prediction_spec['layer'][1]['encoding']['x']['field'] == 'Cycle'
    assert prediction_spec['layer'][1]['encoding']['y']['field'] == 'RUL'
    assert prediction_spec['layer'][2]['encoding']['y']['field'] == 'Threshold'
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
    inference_request = replay_http.calls[-1][2]['json']
    inference_prediction = next(m.value for m in app.metric if m.label == 'Predicted remaining life')
    app.toggle[0].set_value(True).run()
    assert not app.exception and replay_http.calls[-1][2]['json'] == inference_request
    assert next(m.value for m in app.metric if m.label == 'Predicted remaining life') == inference_prediction
    assert any(m.label == 'Actual remaining life' and m.value == '119 cycles' for m in app.metric)
    assert any(m.label == 'Prediction error' and m.value == '-59.0 cycles' for m in app.metric)
    assert any('Prediction error = predicted RUL' in item.help for item in app.metric if item.help)
    app.slider[0].set_value(int(app.slider[0].max)).run()
    assert not app.exception and not app.error
    assert any(m.value == 'Warning active' for m in app.metric)
    assert any(m.label == 'Actual remaining life' and m.value == '0 cycles' for m in app.metric)
    assert sum(call[0] == 'GET' for call in replay_http.calls) == sum(call[0] == 'POST' for call in replay_http.calls)


def test_manual_navigation_is_bounded_synchronized_and_per_engine(replay_http):
    app = open_app()
    app.slider[0].set_value(70).run()
    button(app, 'Previous').click().run()
    assert app.slider[0].value == 69
    assert replay_http.calls[-1][2]['json']['history'][-1]['cycle'] == 69
    button(app, 'Next').click().run()
    assert app.slider[0].value == 70

    app.slider[0].set_value(1).run()
    assert button(app, 'Previous').disabled
    button(app, 'Next').click().run()
    assert app.slider[0].value == 2

    # Each engine remembers its own replay position; unrelated sensor state persists.
    app.slider[0].set_value(70).run()
    app.selectbox[1].select('sensor_2').run()
    app.selectbox[0].select(7).run()
    assert app.slider[0].value == 100 and app.selectbox[1].value == 'sensor_2'
    app.slider[0].set_value(80).run()
    app.selectbox[0].select(4).run()
    assert app.slider[0].value == 70 and app.selectbox[1].value == 'sensor_2'

    app.slider[0].set_value(int(app.slider[0].max)).run()
    assert button(app, 'Next').disabled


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
    assert button(app, 'Retry').label == 'Retry'
    replay_http.failure = None
    button(app, 'Retry').click().run()
    assert not app.exception and not app.error
    assert app.metric


def test_mismatched_response_is_not_displayed(replay_http):
    replay_http.corrupt = lambda result: result.update(model_sha256='0' * 64)
    app = open_app()
    assert not app.exception and not app.metric
    assert 'different model' in app.error[0].value
    replay_http.corrupt = None
    button(app, 'Retry').click().run()
    assert not app.exception and not app.error and app.metric


def test_invalid_metadata_is_handled(replay_http):
    del replay_http.metadata['replay']
    app = open_app()
    assert not app.exception and not app.metric
    assert 'metadata' in app.error[0].value
