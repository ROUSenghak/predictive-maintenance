from pathlib import Path
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not (ROOT/'artifacts/frozen/freeze.json').exists(), reason='Frozen fitted artifact not yet created')
def test_replay_app_and_short_history():
    app = AppTest.from_file(str(ROOT/'app/streamlit_app.py'), default_timeout=30).run()
    assert not app.exception
    assert any('Predicted remaining life' == m.label for m in app.metric)
    app.slider[0].set_value(10).run()
    assert not app.exception
    assert any(m.value == 'Insufficient history' for m in app.metric)
    assert any('repetitions' in item.value for item in app.info)
    app.slider[0].set_value(int(app.slider[0].max)).run()
    assert not app.exception
    assert any('True remaining life' in item.value and '**0 cycles**' in item.value for item in app.markdown)
