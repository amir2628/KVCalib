import numpy as np
import pytest

from kvcalib.core.risk_control import ConformalRiskControl


def test_hand_computed_threshold_selection():
    # 4 calibration prompts, 3 budgets, hand-computed corrected risk.
    budget_grid = [1, 2, 3]
    losses = np.array(
        [
            [0.8, 0.4, 0.0],
            [1.0, 0.6, 0.2],
            [0.6, 0.2, 0.0],
            [0.8, 0.4, 0.2],
        ]
    )
    # raw means: [0.8, 0.4, 0.1]; n=4, bound=1 -> corrected = 0.8*raw + 0.2
    # corrected: [0.84, 0.52, 0.28]
    crc = ConformalRiskControl()

    outcome = crc.select(budget_grid, losses, alpha=0.3, bound=1.0)
    assert outcome.selected_budget == 3
    assert not outcome.fell_back_to_max
    np.testing.assert_allclose(
        [e.corrected_risk for e in outcome.risk_curve], [0.84, 0.52, 0.28], atol=1e-9
    )

    outcome_tight = crc.select(budget_grid, losses, alpha=0.2, bound=1.0)
    assert outcome_tight.fell_back_to_max
    assert outcome_tight.selected_budget == 3  # lambda_max fallback


def test_theorem_guarantee_holds_by_construction_at_the_boundary():
    # At alpha = corrected_risk(budget), that budget should be selected (inf is closed).
    budget_grid = [10, 20]
    losses = np.array([[1.0, 0.0]] * 9)  # n=9
    crc = ConformalRiskControl()
    # corrected at budget=20: (9/10)*0 + 1/10 = 0.1
    outcome = crc.select(budget_grid, losses, alpha=0.1, bound=1.0)
    assert outcome.selected_budget == 20
    assert not outcome.fell_back_to_max


def test_rejects_non_ascending_grid():
    crc = ConformalRiskControl()
    with pytest.raises(ValueError):
        crc.select([2, 1], np.zeros((3, 2)), alpha=0.1)


def test_rejects_out_of_bound_losses():
    crc = ConformalRiskControl()
    with pytest.raises(ValueError):
        crc.select([1, 2], np.array([[0.5, 1.5]]), alpha=0.1)


def test_rejects_bad_alpha():
    crc = ConformalRiskControl()
    with pytest.raises(ValueError):
        crc.select([1, 2], np.zeros((3, 2)), alpha=1.5)
