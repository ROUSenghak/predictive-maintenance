"""Pure presentation helpers for the Streamlit historical replay.

These functions deliberately contain no model or warning logic.  They keep UI
state, chart annotations, and retrospective calculations easy to test without
starting Streamlit or loading the frozen predictor.
"""


def cycle_state_key(engine_id: int) -> str:
    """Return the per-engine Streamlit state key for the cycle slider."""
    return f"cycle_{int(engine_id)}"


def clamp_cycle(cycle: int, last_cycle: int) -> int:
    """Clamp a replay position to the valid one-based trajectory bounds."""
    if last_cycle < 1:
        raise ValueError("A replay trajectory must contain at least one cycle.")
    return min(max(int(cycle), 1), int(last_cycle))


def initial_cycle(last_cycle: int, preferred: int = 100) -> int:
    """Choose a useful initial position without exceeding the trajectory."""
    return clamp_cycle(preferred, last_cycle)


def step_cycle(cycle: int, step: int, last_cycle: int) -> int:
    """Move a replay position by ``step`` while respecting its boundaries."""
    return clamp_cycle(int(cycle) + int(step), last_cycle)


def model_window_bounds(cycle: int, window_cycles: int) -> tuple[int, int, int]:
    """Return the observed inclusive bounds and left-padding for an endpoint.

    A full 30-cycle window ending at cycle 100 spans cycles 71--100.  Before a
    full history exists, the frozen procedure repeats cycle 1 on the left; the
    returned bounds cover only real observations and ``padded_cycles`` reports
    how many repeated rows are also used.
    """
    if cycle < 1 or window_cycles < 1:
        raise ValueError("Cycle and window length must be positive.")
    start = max(1, int(cycle) - int(window_cycles) + 1)
    padded_cycles = max(0, int(window_cycles) - int(cycle))
    return start, int(cycle), padded_cycles


def retrospective_values(
    predicted_rul: float, cycle: int, failure_cycle: int
) -> tuple[int, float]:
    """Return historical truth and signed error for an observed endpoint."""
    if cycle < 1 or failure_cycle < cycle:
        raise ValueError("Failure cycle must be at or after the observed cycle.")
    actual_rul = int(failure_cycle) - int(cycle)
    return actual_rul, float(predicted_rul) - actual_rul
