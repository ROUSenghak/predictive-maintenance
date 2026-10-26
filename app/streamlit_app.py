"""API-backed, causal replay of complete held-out development trajectories."""
import altair as alt
import pandas as pd
import streamlit as st
from app.api_client import APIError, ReplayClient
from app.replay_state import (
    cycle_state_key,
    initial_cycle,
    model_window_bounds,
    retrospective_values,
    step_cycle,
)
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


def move_cycle(state_key, step, last_cycle):
    """Button callback that keeps navigation and the keyed slider synchronized."""
    current = st.session_state.get(state_key, initial_cycle(last_cycle))
    st.session_state[state_key] = step_cycle(current, step, last_cycle)


st.title("Engine life replay")
st.caption("NASA C-MAPSS FD001 · Simulated degradation · Remaining life measured in cycles")
st.write(
    "Replay an engine one observed cycle at a time. Remaining useful life (RUL) "
    "is the model's estimate of how many cycles remain before the simulated failure endpoint."
)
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
    cycle_positions = st.session_state.setdefault("cycle_positions", {})
    previous_engine = st.session_state.get("active_replay_engine")
    if previous_engine is not None:
        previous_key = cycle_state_key(previous_engine)
        if previous_key in st.session_state:
            cycle_positions[str(previous_engine)] = int(st.session_state[previous_key])
    engine = st.selectbox("Held-out engine", replay_info['evaluation_engine_ids'], key='engine')
    engine_data = data.loc[data.engine_id == engine].copy()
    last_cycle = int(engine_data.cycle.max())
    state_key = cycle_state_key(engine)
    if state_key not in st.session_state:
        saved_cycle = cycle_positions.get(str(engine), initial_cycle(last_cycle))
        st.session_state[state_key] = step_cycle(saved_cycle, 0, last_cycle)
    st.session_state.active_replay_engine = engine
    previous, indicator, following = st.columns([1, 1.4, 1])
    previous.button(
        "Previous",
        disabled=st.session_state[state_key] <= 1,
        on_click=move_cycle,
        args=(state_key, -1, last_cycle),
        use_container_width=True,
    )
    indicator.markdown(f"**Cycle {st.session_state[state_key]}**")
    following.button(
        "Next",
        disabled=st.session_state[state_key] >= last_cycle,
        on_click=move_cycle,
        args=(state_key, 1, last_cycle),
        use_container_width=True,
    )
    cycle = st.slider(
        "Observed cycle",
        1,
        last_cycle,
        key=state_key,
        help="Only measurements through this cycle are sent to the prediction API.",
    )
    cycle_positions[str(engine)] = int(cycle)
    st.session_state.cycle_positions = cycle_positions
    sensors = replay_info['sensor_names']
    sensor = st.selectbox(
        "Sensor",
        sensors,
        index=sensors.index('sensor_11') if 'sensor_11' in sensors else 0,
        key="sensor",
        help="Choose one retained measurement to inspect; the model uses all retained measurements.",
    )
    evaluation_mode = st.toggle(
        "Retrospective evaluation",
        value=False,
        key="evaluation_mode",
        help="Reveal simulated ground truth and signed prediction error for historical analysis.",
    )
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
a.metric(
    "Predicted remaining life",
    f"{prediction:.1f} cycles",
    help="An uncapped point estimate from observations available through the selected cycle.",
)
b.metric("Warning status", status)
c.metric("Current observation", f"Cycle {cycle}")
if padded:
    st.info(f"This endpoint uses {padded} repetitions of the first observation to fill the {window}-cycle window. "
            f"Warnings require at least {warning_config['minimum_real_history']} real observations. Short-history accuracy was not separately validated.")
st.write(f"A warning starts after **{warning_config['consecutive_cycles']} consecutive predictions at or below "
         f"{warning_config['threshold_cycles']:g} cycles**, and stays active for the rest of the replay. It is an illustrative rule, not a maintenance recommendation.")

if evaluation_mode:
    actual_rul, signed_error = retrospective_values(prediction, cycle, last_cycle)
    st.subheader("Retrospective evaluation")
    truth, error = st.columns(2)
    truth.metric("Actual remaining life", f"{actual_rul} cycles")
    error.metric(
        "Prediction error",
        f"{signed_error:+.1f} cycles",
        help="Prediction error = predicted RUL − actual RUL. Positive values are overestimates.",
    )
    st.caption(
        "Ground truth uses the eventual simulated failure endpoint. It is available only "
        "because this is a completed historical trajectory; it is never sent to the model "
        "and does not affect predictions or warnings."
    )

left, right = st.columns(2)
with left:
    st.subheader("Available sensor history")
    sensor_frame = pd.DataFrame(result['sensor_history']).rename(columns={'cycle': 'Cycle', 'value': 'Measurement'})
    window_start, window_end, window_padding = model_window_bounds(cycle, window)
    window_label = f"Model feature window · cycles {window_start}–{window_end}"
    window_frame = pd.DataFrame({
        'Window start': [window_start - 0.5],
        'Window end': [window_end + 0.5],
        'Window': [window_label],
    })
    band = alt.Chart(window_frame).mark_rect(color='#f2b134', opacity=0.18).encode(
        x=alt.X('Window start:Q'),
        x2='Window end:Q',
        tooltip=[alt.Tooltip('Window:N')],
    )
    line = alt.Chart(sensor_frame).mark_line(color='#00798c').encode(
        x=alt.X('Cycle:Q', title='Observed cycle'),
        y=alt.Y('Measurement:Q', title=f'{sensor} · training-standardized units (z)', scale=alt.Scale(zero=False)),
        tooltip=[alt.Tooltip('Cycle:Q'), alt.Tooltip('Measurement:Q', format='.3f')],
    )
    endpoint = alt.Chart(sensor_frame.tail(1)).mark_point(
        color='#005b66', filled=True, size=85
    ).encode(
        x='Cycle:Q',
        y='Measurement:Q',
        tooltip=[alt.Tooltip('Cycle:Q'), alt.Tooltip('Measurement:Q', format='.3f')],
    )
    st.altair_chart((band + line + endpoint).properties(height=310), width='stretch')
    padding_note = (
        f" The procedure also repeats cycle 1 {window_padding} times on the left at this early endpoint."
        if window_padding else ""
    )
    st.caption(
        f"The amber band marks the {window}-cycle temporal span used to compute means and slopes "
        f"for all {metadata['measurement_count']} retained measurements.{padding_note} "
        "Normalization uses only fitted training parameters; future observations are hidden."
    )
with right:
    st.subheader("Predictions available so far")
    if predicted_history.empty:
        st.caption("The history plot begins at cycle 30. The padded endpoint prediction is shown above.")
    else:
        plotting = predicted_history[['cycle', 'prediction']].rename(
            columns={'cycle': 'Cycle', 'prediction': 'Predicted RUL'}
        )
        if evaluation_mode:
            plotting['True RUL · retrospective'] = last_cycle-plotting.Cycle
        long = plotting.melt('Cycle', var_name='Series', value_name='RUL')
        series_colors = ['#00798c', '#777777'] if evaluation_mode else ['#00798c']
        chart = alt.Chart(long).mark_line(strokeWidth=2).encode(
            x=alt.X('Cycle:Q', title='Observed cycle'),
            y=alt.Y('RUL:Q', title='Remaining useful life (cycles)', scale=alt.Scale(zero=False)),
            color=alt.Color(
                'Series:N',
                scale=alt.Scale(range=series_colors),
                legend=alt.Legend(orient='bottom', title=None),
            ),
            tooltip=[
                alt.Tooltip('Cycle:Q'),
                alt.Tooltip('Series:N'),
                alt.Tooltip('RUL:Q', title='RUL (cycles)', format='.1f'),
            ],
        )
        current_prediction = plotting.loc[
            plotting.Cycle == cycle, ['Cycle', 'Predicted RUL']
        ].rename(columns={'Predicted RUL': 'RUL'})
        marker = alt.Chart(current_prediction).mark_point(
            color='#00798c', filled=True, size=110
        ).encode(
            x='Cycle:Q',
            y='RUL:Q',
            tooltip=[
                alt.Tooltip('Cycle:Q'),
                alt.Tooltip('RUL:Q', title='Predicted RUL (cycles)', format='.1f'),
            ],
        )
        threshold_label = f"Warning threshold · {warning_config['threshold_cycles']:g} cycles"
        threshold_frame = pd.DataFrame({
            'Threshold': [warning_config['threshold_cycles']],
            'Label': [threshold_label],
        })
        rule = alt.Chart(threshold_frame).mark_rule(
            strokeDash=[5, 4], color='#b35c00'
        ).encode(
            y='Threshold:Q',
            tooltip=[alt.Tooltip('Label:N')],
        )
        label = alt.Chart(threshold_frame).mark_text(
            align='right', baseline='bottom', dx=-4, dy=-4, color='#8a4700', fontSize=11
        ).encode(y='Threshold:Q', text='Label:N')
        st.altair_chart((chart + marker + rule + label).properties(height=310), width='stretch')
        st.caption(
            "Predictions use only the observations available at each plotted cycle. They may "
            "rise as new measurements change the regression estimate; no smoothing or monotonic "
            "constraint is applied."
        )

with st.expander("How the replay and model work"):
    st.write(
        f"Each observed cycle is one simulated operating record. At the selected endpoint, the "
        f"model receives the most recent {window} cycles of {metadata['measurement_count']} retained "
        "settings/sensors after applying preprocessing fitted only on training engines. For each "
        "measurement it uses the window mean and chronological slope; engine identity, labels, "
        "future readings, lifetime, and actual RUL are not predictor inputs."
    )
    st.write(
        "RUL is a point estimate, so successive predictions can fluctuate when new sensor evidence "
        "arrives. The warning policy uses only this prediction history. Retrospective actual RUL is "
        "hidden by default because a live engine's eventual failure time would not be known."
    )
with st.expander("Reliability and scope"):
    st.write("No calibrated interval is displayed. The engine-level uncertainty experiment is archived in the technical report; the small, previously explored evaluation fleet does not establish operational coverage. Disagreement across neural initializations is not a prediction interval.")
    st.write("These engines are held out from this fitted model, but the development fleet has informed model selection. The official test uses truncated endpoints and is reported separately. No observed maintenance savings, real-machine performance, or industrial readiness is claimed.")
    st.caption("Warning evaluation definitions: timely lead 10–60 cycles; premature lead >60; late lead 1–9; missed if no warning before failure. These are declared research thresholds, not supplied maintenance costs.")
