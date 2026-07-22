"""Property-based tests on the CRC math itself (arbitrary generated inputs, not just
the hand-picked cases in tests/unit/test_risk_control.py)."""

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from kvcalib.core.risk_control import ConformalRiskControl


@st.composite
def grid_losses_alpha(draw):
    grid_size = draw(st.integers(min_value=2, max_value=8))
    start = draw(st.integers(min_value=1, max_value=50))
    steps = draw(
        st.lists(st.integers(min_value=1, max_value=50), min_size=grid_size - 1, max_size=grid_size - 1)
    )
    grid = [start]
    for s in steps:
        grid.append(grid[-1] + s)

    n = draw(st.integers(min_value=1, max_value=100))
    bound = 1.0
    losses = draw(
        st.lists(
            st.lists(
                st.floats(min_value=0.0, max_value=bound, allow_nan=False, allow_infinity=False),
                min_size=grid_size,
                max_size=grid_size,
            ),
            min_size=n,
            max_size=n,
        )
    )
    alpha = draw(st.floats(min_value=0.01, max_value=0.99, allow_nan=False))
    return grid, np.array(losses), alpha, bound


@given(grid_losses_alpha())
@settings(max_examples=200)
def test_threshold_selection_never_crashes_and_stays_in_grid(data):
    grid, losses, alpha, bound = data
    outcome = ConformalRiskControl().select(grid, losses, alpha, bound=bound)
    assert outcome.selected_budget in grid
    assert 0 <= outcome.selected_index < len(grid)
    assert len(outcome.risk_curve) == len(grid)


@given(grid_losses_alpha())
@settings(max_examples=200)
def test_selected_index_is_the_smallest_feasible_one(data):
    grid, losses, alpha, bound = data
    outcome = ConformalRiskControl().select(grid, losses, alpha, bound=bound)
    corrected = [e.corrected_risk for e in outcome.risk_curve]
    if outcome.fell_back_to_max:
        assert all(c > alpha for c in corrected)
        assert outcome.selected_index == len(grid) - 1
    else:
        assert corrected[outcome.selected_index] <= alpha
        assert all(c > alpha for c in corrected[: outcome.selected_index])


@given(grid_losses_alpha())
@settings(max_examples=200)
def test_corrected_risk_matches_closed_form(data):
    grid, losses, alpha, bound = data
    outcome = ConformalRiskControl().select(grid, losses, alpha, bound=bound)
    n = losses.shape[0]
    expected = (n / (n + 1)) * losses.mean(axis=0) + bound / (n + 1)
    actual = np.array([e.corrected_risk for e in outcome.risk_curve])
    np.testing.assert_allclose(actual, expected, atol=1e-9)
