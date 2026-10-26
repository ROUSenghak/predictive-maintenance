import pytest

from app.replay_state import (
    clamp_cycle,
    cycle_state_key,
    initial_cycle,
    model_window_bounds,
    retrospective_values,
    step_cycle,
)


def test_cycle_state_and_valid_replay_bounds():
    assert cycle_state_key(7) == "cycle_7"
    assert initial_cycle(189) == 100
    assert initial_cycle(60) == 60
    assert clamp_cycle(-5, 189) == 1
    assert clamp_cycle(500, 189) == 189
    assert step_cycle(1, -1, 189) == 1
    assert step_cycle(189, 1, 189) == 189
    assert step_cycle(70, -1, 189) == 69
    with pytest.raises(ValueError):
        clamp_cycle(1, 0)


@pytest.mark.parametrize(
    ("cycle", "expected"),
    [
        (1, (1, 1, 29)),
        (29, (1, 29, 1)),
        (30, (1, 30, 0)),
        (100, (71, 100, 0)),
        (189, (160, 189, 0)),
    ],
)
def test_model_window_boundaries(cycle, expected):
    assert model_window_bounds(cycle, 30) == expected


def test_retrospective_alignment_and_signed_error():
    assert retrospective_values(25.5, cycle=100, failure_cycle=140) == (40, -14.5)
    assert retrospective_values(45.5, cycle=100, failure_cycle=140) == (40, 5.5)
    assert retrospective_values(0.0, cycle=140, failure_cycle=140) == (0, 0.0)
    with pytest.raises(ValueError):
        retrospective_values(1.0, cycle=141, failure_cycle=140)
