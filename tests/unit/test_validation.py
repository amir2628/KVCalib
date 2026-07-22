import math

import numpy as np
import pytest

from kvcalib.core.validation import (
    InsufficientCalibrationDataError,
    check_minimum_calibration_size,
    minimum_calibration_size,
    monotonicity_check,
)


def test_minimum_n_formula():
    assert minimum_calibration_size(alpha=0.05, bound=1.0) == math.ceil(1 / 0.05)
    assert minimum_calibration_size(alpha=0.2, bound=1.0) == 5
    assert minimum_calibration_size(alpha=0.1, bound=1.0) == 10


def test_minimum_n_is_conservative_not_exactly_tight_for_non_exact_divisors():
    # The exact minimal n satisfying B/(n+1) < alpha is 6 here (n=6 -> 1/7 = 0.1429 <
    # 0.15; n=5 -> 1/6 = 0.1667, not < 0.15). ceil(1/0.15) returns 7: one more than
    # strictly necessary, by design -- see minimum_calibration_size's docstring.
    n_min = minimum_calibration_size(alpha=0.15, bound=1.0)
    assert n_min == 7
    exact_tight_n = 6
    assert 1.0 / (exact_tight_n + 1) < 0.15  # confirms 6 would already have sufficed
    assert n_min == exact_tight_n + 1  # confirms the guard is one-more-than-tight, safely


def test_minimum_n_guard_raises_below_boundary():
    n_min = minimum_calibration_size(alpha=0.05)
    with pytest.raises(InsufficientCalibrationDataError):
        check_minimum_calibration_size(n_min - 1, alpha=0.05)


def test_minimum_n_guard_passes_at_boundary():
    n_min = minimum_calibration_size(alpha=0.05)
    check_minimum_calibration_size(n_min, alpha=0.05)  # should not raise


def test_monotonicity_check_passes_non_increasing_curve():
    budget_grid = [1, 2, 3]
    losses = np.array([[0.9, 0.5, 0.1], [1.0, 0.6, 0.2], [0.8, 0.4, 0.0]])
    report = monotonicity_check(budget_grid, losses)
    assert report.passed
    assert report.mean_curve_violations == []


def test_monotonicity_check_flags_non_monotone_mean_curve():
    budget_grid = [1, 2, 3]
    # mean at budget=2 is deliberately higher than at budget=1.
    losses = np.array([[0.1, 0.9, 0.05], [0.1, 0.9, 0.05], [0.1, 0.9, 0.05]])
    report = monotonicity_check(budget_grid, losses)
    assert not report.passed
    assert report.mean_curve_violations == [(1, 2, pytest.approx(0.8))]


def test_monotonicity_check_tolerates_small_per_prompt_noise_if_mean_curve_ok():
    budget_grid = [1, 2, 3]
    # one prompt ticks up slightly at budget 2 (noise), but the mean curve is fine.
    losses = np.array(
        [
            [0.50, 0.51, 0.10],
            [0.60, 0.20, 0.05],
            [0.55, 0.15, 0.02],
        ]
    )
    report = monotonicity_check(budget_grid, losses, tolerance=1e-9)
    assert report.per_prompt_violation_rate > 0
    assert report.passed  # mean curve is still non-increasing
