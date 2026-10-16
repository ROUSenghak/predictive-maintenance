"""Engine-level calibration. No independence claim for overlapping windows."""
import math
import numpy as np
import pandas as pd
from scipy.stats import binomtest


def calibration_quantile(scores, alpha=.1):
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or not len(scores) or not np.isfinite(scores).all() or (scores < 0).any():
        raise ValueError("Expected one finite nonnegative score per calibration engine.")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between zero and one.")
    rank = math.ceil((len(scores)+1)*(1-alpha))
    return (float(np.sort(scores)[rank-1]) if rank <= len(scores) else float('inf')), rank


def sampled_endpoints(frame, seed=6042):
    rows = []
    for engine, group in frame.groupby("engine_id", sort=True):
        group = group.sort_values("end_cycle")
        # The rule depends on the eligible lifetime; it is retrospective, not a stopping rule.
        j = np.random.default_rng(seed+int(engine)).integers(len(group))
        rows.append(group.iloc[[j]])
    return pd.concat(rows, ignore_index=True)


def coverage_summary(success):
    success = np.asarray(success, dtype=bool)
    ci = binomtest(int(success.sum()), len(success)).proportion_ci(method="exact")
    return dict(successes=int(success.sum()), engines=len(success), coverage=float(success.mean()),
                descriptive_binomial_lower=float(ci.low), descriptive_binomial_upper=float(ci.high))


def evaluate_uncertainty(calibration, evaluation, config):
    """Return scores, empirical evaluation, and q. Rank guarantees require fresh exchangeable engines."""
    if set(calibration.engine_id) & set(evaluation.engine_id):
        raise ValueError("Calibration and evaluation engines overlap.")
    c = calibration.assign(absolute_error=abs(calibration.prediction-calibration.actual_rul))
    e = evaluation.assign(absolute_error=abs(evaluation.prediction-evaluation.actual_rul))
    maxima = c.groupby("engine_id").absolute_error.max().rename("trajectory_score").reset_index()
    endpoints_c = sampled_endpoints(c, config["endpoint_seed"])
    endpoints_e = sampled_endpoints(e, config["endpoint_seed"])
    scores = maxima.merge(endpoints_c[["engine_id", "end_cycle", "absolute_error"]].rename(
        columns={"end_cycle": "sampled_end_cycle", "absolute_error": "endpoint_score"}), validate="one_to_one")
    records, stages, widths = [], [], {}
    for target, column in [("trajectory", "trajectory_score"), ("endpoint", "endpoint_score")]:
        q, rank = calibration_quantile(scores[column], config["alpha"])
        if not np.isfinite(q):
            raise ValueError("Too few calibration engines for a finite interval at requested alpha.")
        widths[target] = q
        success = e.groupby("engine_id").absolute_error.max() <= q if target == "trajectory" else endpoints_e.absolute_error <= q
        relevant = e if target == "trajectory" else endpoints_e
        records.append(dict(target=target, alpha=config["alpha"], calibration_engines=len(scores), rank=rank,
            half_width=q, width=2*q, window_or_endpoint_coverage=float((relevant.absolute_error <= q).mean()),
            **coverage_summary(success)))
        for label, mask in [("0–30", relevant.actual_rul <= 30), ("31–100", relevant.actual_rul.between(31, 100)),
                            (">100", relevant.actual_rul > 100)]:
            group = relevant.loc[mask]
            stages.append(dict(target=target, stage=label, observations=len(group), engines=group.engine_id.nunique(),
                empirical_coverage=float((group.absolute_error <= q).mean()) if len(group) else np.nan, width=2*q))
    e["trajectory_lower"] = e.prediction-widths["trajectory"]
    e["trajectory_upper"] = e.prediction+widths["trajectory"]
    e["trajectory_covered"] = e.absolute_error <= widths["trajectory"]
    return scores, pd.DataFrame(records), pd.DataFrame(stages), e, widths
