"""Causal point-prediction warning rule; retrospective outcomes are separate."""
import numpy as np
import pandas as pd


def warning_states(cycles, predictions, config):
    cycles, predictions = np.asarray(cycles), np.asarray(predictions, dtype=float)
    if cycles.shape != predictions.shape or cycles.ndim != 1 or not np.isfinite(predictions).all():
        raise ValueError("Invalid warning inputs.")
    if len(cycles) > 1 and not (np.diff(cycles) == 1).all():
        raise ValueError("Warning cycles must be consecutive.")
    count, latched, result = 0, False, []
    for cycle, prediction in zip(cycles, predictions):
        eligible = cycle >= config["minimum_real_history"]
        count = count+1 if eligible and prediction <= config["threshold_cycles"] else 0
        current = count >= config["consecutive_cycles"]
        latched = (latched or current) if config["latching"] else current
        result.append(bool(latched and eligible))
    return np.asarray(result, dtype=bool)


def evaluate_warnings(predictions, config):
    rows, trajectories = [], []
    for engine, frame in predictions.groupby("engine_id", sort=True):
        frame = frame.sort_values("end_cycle").copy()
        lifetime = np.unique(frame.end_cycle+frame.actual_rul)
        if len(lifetime) != 1 or frame.actual_rul.iloc[-1] != 0:
            raise ValueError("Warning replay requires a complete labelled held-out trajectory.")
        states = warning_states(frame.end_cycle, frame.prediction, config)
        frame["warning"] = states
        trajectories.append(frame)
        cycle = int(frame.loc[states, "end_cycle"].iloc[0]) if states.any() else None
        lead = int(lifetime[0]-cycle) if cycle is not None else None
        missed = lead is None or lead <= 0
        rows.append(dict(engine_id=int(engine), failure_cycle=int(lifetime[0]), first_warning_cycle=cycle,
            warning_lead_cycles=lead, missed=missed,
            premature=lead is not None and lead > config["premature_lead_above"],
            timely=lead is not None and config["minimum_timely_lead"] <= lead <= config["premature_lead_above"],
            late=lead is not None and 0 < lead < config["minimum_timely_lead"]))
    engines = pd.DataFrame(rows)
    summary = {"engines": len(engines), **{k: int(engines[k].sum()) for k in ["missed", "premature", "timely", "late"]},
               "median_lead_among_warnings": float(engines.warning_lead_cycles.median()) if engines.warning_lead_cycles.notna().any() else None}
    return engines, pd.concat(trajectories, ignore_index=True), summary
