"""API-backed, causal replay of complete held-out development trajectories."""
import altair as alt
import pandas as pd
import streamlit as st
from app.api_client import APIError, ReplayClient
from fd001.data import project_root, load_training, COLUMNS

st.set_page_config(page_title="FD001 · Engine life replay", page_icon="📈", layout="wide")
st.html('''<style>
  [data-testid="stMetricValue"] {white-space: normal; overflow: visible; font-size: 1.7rem;}
  @media (max-width: 1100px) {
    [data-testid="stMain"] [data-testid="stHorizontalBlock"] {flex-direction: column;}
    [data-testid="stMain"] [data-testid="stColumn"] {width: 100% !important; flex: 1 1 100% !important; min-width: 0 !important;}
  }
</style>''')
ROOT = project_root()


@st.cache_data
def load_data():
    return load_training(ROOT)


def stop_for_api_error(error):
    st.error(str(error))
    if st.button("Retry", key="retry_api"):
        st.rerun()
    st.stop()


st.title("Engine life replay")
st.caption("NASA C-MAPSS FD001 · Simulated degradation · Remaining life measured in cycles")
client = ReplayClient()
try:
    metadata = client.model_info()
except APIError as error:
    stop_for_api_error(error)
replay_info = metadata['replay']
window = metadata['window_cycles']
warning_config = replay_info['warning']
data = load_data()
if not set(replay_info['evaluation_engine_ids']).issubset(set(data.engine_id)):
    stop_for_api_error(APIError("The API engine list does not match the local FD001 data. Check the API and data configuration."))
with st.sidebar:
    st.subheader("Replay controls")
    engine = st.selectbox("Held-out engine", replay_info['evaluation_engine_ids'], key='engine')
    engine_data = data.loc[data.engine_id == engine].copy()
    last_cycle = int(engine_data.cycle.max())
    cycle = st.slider("Observed cycle", 1, last_cycle, min(100, last_cycle), key=f'cycle_{engine}')
    sensors = replay_info['sensor_names']
    sensor = st.selectbox("Sensor", sensors, index=sensors.index('sensor_11') if 'sensor_11' in sensors else 0)
    show_truth = st.checkbox("Show retrospective RUL on plot", value=False)
    st.divider()
    st.write(f"**Model:** HGB · {metadata['representation'].replace('_', ' ')}")
    st.caption(f"{window}-cycle history · uncapped targets · frozen procedure")
    st.caption(f"Fitted on {replay_info['training_engine_count']} engines; calibration uses {replay_info['calibration_engine_count']} "
               f"and replay uses {len(replay_info['evaluation_engine_ids'])} separate engines. All belong to the previously explored development fleet.")

available = engine_data.loc[engine_data.cycle <= cycle, COLUMNS].copy()
try:
    result = client.replay(available.to_dict(orient='records'), sensor, metadata)
except APIError as error:
    stop_for_api_error(error)
prediction, padded = result['predicted_rul_cycles'], result['padded_cycles']
predicted_history = pd.DataFrame(result['prediction_history'], columns=['cycle', 'prediction', 'warning'])
status = "Warning active" if result['warning_active'] else ("Insufficient history" if cycle < window else "No warning")
a, b, c = st.columns(3)
a.metric("Predicted remaining life", f"{prediction:.1f} cycles")
b.metric("Warning status", status)
c.metric("Observed history", f"{cycle} cycles")
if padded:
    st.info(f"This endpoint uses {padded} repetitions of the first observation to fill the {window}-cycle window. "
            f"Warnings require at least {warning_config['minimum_real_history']} real observations. Short-history accuracy was not separately validated.")
st.write(f"A warning starts after **{warning_config['consecutive_cycles']} consecutive predictions at or below "
         f"{warning_config['threshold_cycles']:g} cycles**, and stays active for the rest of the replay. It is an illustrative rule, not a maintenance recommendation.")

left, right = st.columns(2)
with left:
    st.subheader("Available sensor history")
    sensor_frame = pd.DataFrame(result['sensor_history']).rename(columns={'cycle': 'Cycle', 'value': 'Measurement'})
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
        plotting = predicted_history[['cycle', 'prediction']].rename(columns={'cycle': 'Cycle', 'prediction': 'Predicted RUL'})
        if show_truth:
            plotting['True RUL · retrospective'] = last_cycle-plotting.Cycle
        long = plotting.melt('Cycle', var_name='Series', value_name='RUL')
        chart = alt.Chart(long).mark_line().encode(
            x=alt.X('Cycle:Q', title='Observed cycle'), y=alt.Y('RUL:Q', title='Remaining life (cycles)', scale=alt.Scale(zero=False)),
            color=alt.Color('Series:N', scale=alt.Scale(range=['#00798c', '#777777']), legend=alt.Legend(orient='bottom')),
            tooltip=['Cycle:Q', 'Series:N', alt.Tooltip('RUL:Q', format='.1f')])
        rule = alt.Chart(pd.DataFrame({'threshold': [warning_config['threshold_cycles']]})).mark_rule(strokeDash=[4, 4], color='#b35c00').encode(y='threshold:Q')
        st.altair_chart((chart+rule).properties(height=310), width='stretch')

st.subheader("Retrospective evaluation information")
st.write(f"True remaining life at this cycle: **{last_cycle-cycle} cycles**. This value uses the eventual simulated failure time and is excluded from prediction and warning inputs.")
with st.expander("Reliability and scope"):
    st.write("No calibrated interval is displayed. The engine-level uncertainty experiment is archived in the technical report; the small, previously explored evaluation fleet does not establish operational coverage. Disagreement across neural initializations is not a prediction interval.")
    st.write("These engines are held out from this fitted model, but the development fleet has informed model selection. The official test uses truncated endpoints and is reported separately. No observed maintenance savings, real-machine performance, or industrial readiness is claimed.")
    st.caption("Warning evaluation definitions: timely lead 10–60 cycles; premature lead >60; late lead 1–9; missed if no warning before failure. These are declared research thresholds, not supplied maintenance costs.")
