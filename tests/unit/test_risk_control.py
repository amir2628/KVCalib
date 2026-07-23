import numpy as np
import pytest

from kvcalib.core.risk_control import ConformalRiskControl, MondrianRiskControl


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


def _mondrian_calibration():
    # alpha=0.3 -> n_min = ceil(1/0.3) = 4.
    budget_grid = [1, 2, 3]
    # Group "big" (n=5): zero loss at every budget -> its own corrected risk is a flat
    # 1/6 =~ 0.1667 at every budget, so its own CRC search picks the smallest budget, 1
    # -- tighter than the pooled result computed below.
    big_losses = np.zeros((5, 3))
    # Group "small" (n=2): below n_min=4, so it must fall back rather than run its own
    # (meaningless, too-small-sample) CRC search.
    small_losses = np.array([[1.0, 0.5, 0.0], [1.0, 0.5, 0.0]])
    losses = np.vstack([big_losses, small_losses])
    groups = ["big"] * 5 + ["small"] * 2
    # Pooled (n=7): raw = [2/7, 1/7, 0]; corrected = (7/8)*raw + 1/8 = [0.375, 0.25, 0.125].
    # alpha=0.3 -> budget=2 is the smallest feasible (0.25 <= 0.3; 0.375 > 0.3).
    return budget_grid, losses, groups


def test_group_conditional_gives_tighter_budget_to_group_that_clears_floor():
    budget_grid, losses, groups = _mondrian_calibration()
    method = MondrianRiskControl(group_by="task")

    outcome = method.select(budget_grid, losses, alpha=0.3, bound=1.0, groups=groups)

    assert outcome.selected_budget == 2  # pooled result, unchanged top-level meaning
    assert not outcome.fell_back_to_max
    assert outcome.group_outcomes is not None
    big = outcome.group_outcomes["big"]
    assert big.n_group == 5
    assert big.selected_budget == 1  # tighter than the pooled budget of 2
    assert not big.fell_back_to_global


def test_group_conditional_falls_back_to_pooled_for_group_below_floor():
    budget_grid, losses, groups = _mondrian_calibration()
    method = MondrianRiskControl(group_by="task")

    outcome = method.select(budget_grid, losses, alpha=0.3, bound=1.0, groups=groups)

    small = outcome.group_outcomes["small"]
    assert small.n_group == 2  # below n_min=4 for alpha=0.3
    assert small.fell_back_to_global
    assert small.selected_budget == outcome.selected_budget  # inherits the pooled value


def test_group_conditional_requires_groups():
    budget_grid, losses, _ = _mondrian_calibration()
    method = MondrianRiskControl(group_by="task")
    with pytest.raises(ValueError):
        method.select(budget_grid, losses, alpha=0.3, bound=1.0)


def test_group_conditional_rejects_mismatched_groups_length():
    budget_grid, losses, groups = _mondrian_calibration()
    method = MondrianRiskControl(group_by="task")
    with pytest.raises(ValueError):
        method.select(budget_grid, losses, alpha=0.3, bound=1.0, groups=groups[:-1])
