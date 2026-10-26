import json
from importlib import metadata
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from fd001.splitting import reliability_split, assert_disjoint
from fd001.uncertainty import calibration_quantile, sampled_endpoints, evaluate_uncertainty
from fd001.warnings import warning_states, evaluate_warnings
from fd001.final_procedure import verify_freeze
from fd001.artifacts import environment, sha256, write_json

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT/'configs/development.json').read_text())


def test_finite_sample_rank_and_small_calibration():
    q, rank = calibration_quantile(np.arange(1, 21), .1)
    assert (q, rank) == (19., 19)
    assert np.isinf(calibration_quantile([1, 2, 3], .1)[0])
    with pytest.raises(ValueError): calibration_quantile([1, np.nan])


def test_engine_level_scores_and_endpoint_sampling():
    split = reliability_split(np.arange(1, 101))
    assert [len(split[k]) for k in ['train', 'calibration', 'evaluation']] == [60, 20, 20]
    assert_disjoint(*split.values())
    frame = pd.DataFrame([{'engine_id': e, 'end_cycle': t, 'actual_rul': 32-t, 'prediction': 32-t+e}
                          for e in range(1, 41) for t in range(30, 33)])
    cal, eva = frame[frame.engine_id <= 20], frame[frame.engine_id > 20]
    a = sampled_endpoints(cal)
    pd.testing.assert_frame_equal(a, sampled_endpoints(cal.sample(frac=1, random_state=5)))
    assert len(a) == 20 and a.engine_id.nunique() == 20
    scores, coverage, _, _, widths = evaluate_uncertainty(cal, eva, CONFIG['reliability'])
    assert len(scores) == 20 and widths['trajectory'] == 19.
    assert (coverage.engines == 20).all() and (coverage.coverage == 0).all()
    with pytest.raises(ValueError): evaluate_uncertainty(cal, cal, CONFIG['reliability'])


def test_warning_is_causal_latched_and_requires_real_history():
    config = CONFIG['warning']
    cycles = np.arange(1, 40)
    predicted = np.full(len(cycles), 20.)
    predicted[35:] = 100.
    states = warning_states(cycles, predicted, config)
    assert not states[:31].any() and states[31:].all()
    for t in range(1, 40):
        np.testing.assert_array_equal(states[:t], warning_states(cycles[:t], predicted[:t], config))
    with pytest.raises(ValueError): warning_states([30, 32], [5., 5.], config)


def test_warning_threshold_consecutive_reset_and_persistence():
    config = CONFIG['warning']
    cycles = np.arange(30, 38)
    # Equality qualifies. A value just above the threshold resets the count;
    # after three new qualifying predictions, the warning latches permanently.
    predictions = np.array([30., 30., 30.01, 30., 29., 30., 200., 200.])
    states = warning_states(cycles, predictions, config)
    np.testing.assert_array_equal(
        states,
        [False, False, False, False, False, True, True, True],
    )


def test_warning_outcomes_need_complete_trajectories():
    frames = []
    for e, lifetime, warning_cycle in [(1, 100, 35), (2, 100, 70), (3, 100, 98), (4, 100, 100)]:
        for t in range(30, lifetime+1):
            frames.append(dict(engine_id=e, end_cycle=t, actual_rul=lifetime-t, prediction=20. if t >= warning_cycle-2 else 80.))
    frame = pd.DataFrame(frames)
    engines, _, counts = evaluate_warnings(frame, CONFIG['warning'])
    assert counts['premature'] == counts['timely'] == counts['late'] == counts['missed'] == 1
    assert engines.warning_lead_cycles.tolist() == [65, 30, 2, 0]
    with pytest.raises(ValueError): evaluate_warnings(frame[frame.end_cycle < 100], CONFIG['warning'])


def test_freeze_tampering_rejected(tmp_path):
    try:
        metadata.version("torch")
    except metadata.PackageNotFoundError:
        pytest.skip("Strict research freeze verification requires the Linux training runtime.")
    (tmp_path/'model.txt').write_text('frozen')
    write_json(tmp_path/'freeze.json', {'frozen_artifacts_sha256': {'model.txt': sha256(tmp_path/'model.txt')},
        'code_sha256': {}, 'environment': environment()})
    verify_freeze(ROOT, tmp_path)
    (tmp_path/'model.txt').write_text('changed')
    with pytest.raises(ValueError, match='changed'): verify_freeze(ROOT, tmp_path)
