"""Local, causal replay of complete held-out development trajectories."""
import json
import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from threadpoolctl import threadpool_limits
from fd001.data import project_root, load_training, COLUMNS
from fd001.features import make_windows
from fd001.final_procedure import verify_freeze
from fd001.models import configure_torch
from fd001.warnings import warning_states

st.set_page_config(page_title="FD001 · Engine life replay", page_icon="📈", layout="wide")
st.html('''<style>
  [data-testid="stMetricValue"] {white-space: normal; overflow: visible; font-size: 1.7rem;}
  @media (max-width: 1100px) {
    [data-testid="stMain"] [data-testid="stHorizontalBlock"] {flex-direction: column;}
    [data-testid="stMain"] [data-testid="stColumn"] {width: 100% !important; flex: 1 1 100% !important; min-width: 0 !important;}
  }
</style>''')
ROOT = project_root()
FROZEN = ROOT/'artifacts/frozen'


@st.cache_resource
def load_procedure():
    verify_freeze(ROOT, FROZEN)
    configure_torch()
    model = joblib.load(FROZEN/'model/predictor.joblib')
    config = json.loads((FROZEN/'config.json').read_text())
    split = json.loads((FROZEN/'split.json').read_text())
    uncertainty = json.loads((FROZEN/'uncertainty.json').read_text())
    return model, config, split, uncertainty


@st.cache_data
def load_data():
    return load_training(ROOT)


def infer_available(model, history, warning_config):
    # Only this observed prefix enters the model and warning calculation.
    with threadpool_limits(limits=4):
        prediction, padded = model.predict_history(history[COLUMNS])
        if len(history) >= 30:
            X, keys = make_windows(history[COLUMNS], model.preprocessor)
            keys['prediction'] = model.predict_windows(X)
            states = warning_states(keys.end_cycle, keys.prediction, warning_config)
            status = bool(states[-1])
        else:
            keys = pd.DataFrame(columns=['end_cycle', 'prediction'])
            status = False
    return prediction, padded, keys, status


st.title("Engine life replay")
st.caption("NASA C-MAPSS FD001 · Simulated degradation · Remaining life measured in cycles")
if not (FROZEN/'freeze.json').exists():
    st.error("The frozen model is missing. Run the documented reliability and freeze commands first.")
    st.stop()
model, config, split, uncertainty = load_procedure()
data = load_data()
with st.sidebar:
    st.subheader("Replay controls")
    engine = st.selectbox("Held-out engine", split['evaluation'], key='engine')
    engine_data = data.loc[data.engine_id == engine].copy()
    last_cycle = int(engine_data.cycle.max())
    cycle = st.slider("Observed cycle", 1, last_cycle, min(100, last_cycle), key=f'cycle_{engine}')
    sensor = st.selectbox("Sensor", [s for s in model.preprocessor.features if s.startswith('sensor_')],
                          index=[s for s in model.preprocessor.features if s.startswith('sensor_')].index('sensor_11'))
    show_truth = st.checkbox("Show retrospective RUL on plot", value=False)
    st.divider()
    st.write(f"**Model:** HGB · {model.model_name.replace('_', ' ')}" if model.model_name not in ['mlp', 'lstm', 'hybrid'] else f"**Model:** {model.model_name}")
    st.caption("30-cycle history · uncapped targets · frozen procedure")
    st.caption("Fitted on 60 engines; calibration and replay each use 20 separate engines. All belong to the previously explored development fleet.")

available = engine_data.loc[engine_data.cycle <= cycle, COLUMNS].copy()
prediction, padded, predicted_history, warning = infer_available(model, available, config['warning'])
status = "Warning active" if warning else ("Insufficient history" if cycle < 30 else "No warning")
a, b, c = st.columns(3)
a.metric("Predicted remaining life", f"{prediction:.1f} cycles")
b.metric("Warning status", status)
c.metric("Observed history", f"{cycle} cycles")
if padded:
    st.info(f"This endpoint uses {padded} repetitions of the first observation to fill the 30-cycle window. Warnings require at least 30 real observations. Short-history accuracy was not separately validated.")
st.write("A warning starts after **three consecutive predictions at or below 30 cycles**, and stays active for the rest of the replay. It is an illustrative rule, not a maintenance recommendation.")

left, right = st.columns(2)
with left:
    st.subheader("Available sensor history")
    values = model.preprocessor.transform(available)
    sensor_frame = pd.DataFrame({'Cycle': available.cycle.to_numpy(), 'Measurement': values[:, model.preprocessor.features.index(sensor)]})
    chart = alt.Chart(sensor_frame).mark_line(color='#00798c').encode(
        x=alt.X('Cycle:Q', title='Observed cycle'),
        y=alt.Y('Measurement:Q', title=f'{sensor} · training-standardized units (z)', scale=alt.Scale(zero=False)),
        tooltip=['Cycle:Q', alt.Tooltip('Measurement:Q', format='.3f')]).properties(height=310)
    st.altair_chart(chart, width='stretch')
    st.caption("Normalization uses only the model's training engines. Future observations are hidden.")
with right:
    st.subheader("Predictions available so far")
    if predicted_history.empty:
        st.caption("The history plot begins at cycle 30. The padded endpoint prediction is shown above.")
    else:
        plotting = predicted_history[['end_cycle', 'prediction']].rename(columns={'end_cycle': 'Cycle', 'prediction': 'Predicted RUL'})
        if show_truth:
            plotting['True RUL · retrospective'] = last_cycle-plotting.Cycle
        long = plotting.melt('Cycle', var_name='Series', value_name='RUL')
        chart = alt.Chart(long).mark_line().encode(
            x=alt.X('Cycle:Q', title='Observed cycle'), y=alt.Y('RUL:Q', title='Remaining life (cycles)', scale=alt.Scale(zero=False)),
            color=alt.Color('Series:N', scale=alt.Scale(range=['#00798c', '#777777']), legend=alt.Legend(orient='bottom')),
            tooltip=['Cycle:Q', 'Series:N', alt.Tooltip('RUL:Q', format='.1f')])
        rule = alt.Chart(pd.DataFrame({'threshold': [30]})).mark_rule(strokeDash=[4, 4], color='#b35c00').encode(y='threshold:Q')
        st.altair_chart((chart+rule).properties(height=310), width='stretch')

st.subheader("Retrospective evaluation information")
st.write(f"True remaining life at this cycle: **{last_cycle-cycle} cycles**. This value uses the eventual simulated failure time and is excluded from prediction and warning inputs.")
with st.expander("Reliability and scope"):
    st.write("No calibrated interval is displayed. The engine-level uncertainty experiment is archived in the technical report; the small, previously explored evaluation fleet does not establish operational coverage. Disagreement across neural initializations is not a prediction interval.")
    st.write("These engines are held out from this fitted model, but the development fleet has informed model selection. The official test uses truncated endpoints and is reported separately. No observed maintenance savings, real-machine performance, or industrial readiness is claimed.")
    st.caption("Warning evaluation definitions: timely lead 10–60 cycles; premature lead >60; late lead 1–9; missed if no warning before failure. These are declared research thresholds, not supplied maintenance costs.")
