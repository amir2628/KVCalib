"""Assumption checks that CRC's guarantee depends on: monotonicity and minimum-n.

CRC (arXiv:2208.02814, Theorem 2.1) guarantees E[L_{n+1}(lambda_hat)] <= alpha under
two conditions this module checks explicitly rather than assumes:

1. Each loss function L_i must be non-increasing in the budget. This is an empirical
   property of the specific backend/loss/task combination in use, not something that
   can be assumed once and reused -- see `monotonicity_check`.
2. The finite-sample correction term B / (n + 1) must not itself exceed alpha, or the
   corrected risk can never fall at or below alpha regardless of how the backend
   performs, and lambda_hat collapses to lambda_max independent of the data -- see
   `minimum_calibration_size` and `check_minimum_calibration_size`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


class InsufficientCalibrationDataError(Exception):
    """Raised when the calibration set is too small for the requested alpha to yield
    a non-degenerate guarantee."""


class MonotonicityViolationError(Exception):
    """Raised when the empirical risk curve is not (population-level) non-increasing
    in budget for the backend/loss/task combination being calibrated."""


@dataclass(frozen=True)
class MonotonicityReport:
    """Diagnostic report from `monotonicity_check`.

    `passed` gates on the *population-level* (mean-across-prompts) risk curve, since
    that is what CRC's threshold search actually operates on. Per-prompt violations
    are reported alongside for transparency even when they don't fail the check: CRC's
    own discussion of the assumption acknowledges that a small rate of per-prompt
    non-monotonicity from sampling noise is expected and survivable, whereas a
    systematic violation of the population-level curve means the backend/loss/task
    combination is not usable as-is.
    """

    passed: bool
    tolerance: float
    per_prompt_violation_rate: float
    mean_curve_violations: list[tuple[int, int, float]]  # (budget_low, budget_high, magnitude)


def monotonicity_check(
    budget_grid: list[int],
    losses: np.ndarray,
    tolerance: float = 1e-9,
) -> MonotonicityReport:
    """Check that empirical loss is non-increasing as budget grows.

    Parameters
    ----------
    budget_grid : list[int]
        Candidate budgets, ascending.
    losses : np.ndarray
        Shape (n_calibration, len(budget_grid)).
    tolerance : float
        Amount by which loss is allowed to increase between adjacent grid points
        before it counts as a violation. Set slightly above zero to absorb floating-
        point noise, not to paper over real violations.
    """
    losses = np.asarray(losses, dtype=float)
    diffs = losses[:, 1:] - losses[:, :-1]  # positive = loss increased = violation
    per_prompt_violations = diffs > tolerance
    per_prompt_violation_rate = float(per_prompt_violations.mean()) if diffs.size else 0.0

    mean_curve = losses.mean(axis=0)
    mean_diffs = mean_curve[1:] - mean_curve[:-1]
    mean_curve_violations = [
        (budget_grid[k], budget_grid[k + 1], float(mean_diffs[k]))
        for k in range(len(mean_diffs))
        if mean_diffs[k] > tolerance
    ]

    return MonotonicityReport(
        passed=len(mean_curve_violations) == 0,
        tolerance=tolerance,
        per_prompt_violation_rate=per_prompt_violation_rate,
        mean_curve_violations=mean_curve_violations,
    )


def minimum_calibration_size(alpha: float, bound: float = 1.0) -> int:
    """A safe (not always exactly tight) floor on n below which CRC's correction
    term can, by itself, force lambda_hat = lambda_max regardless of the data.

    CRC's corrected risk is (n / (n+1)) * R_hat(budget) + B / (n+1). Since R_hat >= 0,
    the corrected risk is always >= B / (n+1); if B / (n+1) >= alpha, no budget can
    ever satisfy the constraint no matter how well the backend performs, so the
    "smallest budget satisfying the constraint" search is empty for every calibration
    set drawn from this backend/loss/task combination and lambda_hat always collapses
    to lambda_max, independent of the measured data. Requiring B / (n+1) < alpha
    strictly gives n > B/alpha - 1, whose smallest integer solution is exactly n =
    floor(B/alpha) when B/alpha isn't an integer, and n = B/alpha when it is.
    `ceil(B/alpha)` (what this function returns) matches the second case but is one
    larger than necessary in the first -- e.g. alpha=0.15 has an exact minimal n of
    6, while `ceil(1/0.15)` returns 7. This function deliberately returns the
    slightly conservative `ceil` value rather than the exact one: computing the
    exact value from a floating-point ratio is fragile in the other direction (e.g.
    `1/0.1` evaluates to a hair under 10 in IEEE 754, so a naive `floor` there would
    under-count), and a guard erring toward "ask for a bit more data than strictly
    required" is the safe direction to be wrong in, whereas erring the other way
    would not be. `n_min` should be treated as a floor, not a target -- larger n
    still gives a smaller effective budget for the same true risk.
    """
    return math.ceil(bound / alpha)


def check_minimum_calibration_size(n: int, alpha: float, bound: float = 1.0) -> None:
    n_min = minimum_calibration_size(alpha, bound)
    if n < n_min:
        raise InsufficientCalibrationDataError(
            f"Calibration set has n={n} prompts, but alpha={alpha} requires at least "
            f"n={n_min} for the finite-sample correction term B/(n+1) to leave any "
            f"room below alpha (bound B={bound}). Below this size, the CRC guarantee "
            f"still technically holds but is meaningless: lambda_hat collapses to "
            f"lambda_max regardless of measured performance. Provide more calibration "
            f"prompts or relax alpha."
        )


def exchangeability_caveat(
    calibrated_at_note: str = "",
    population: str = "the calibration set was drawn from",
) -> str:
    """Plain-language caveat every guarantee string must carry.

    `population` describes what "the same population" means for this guarantee --
    the pooled calibration set by default. Group-conditional guarantees
    (`core.result.render_group_guarantee`) pass a group-scoped description instead,
    so this sentence never implies more than within-group exchangeability for a
    per-group guarantee -- it says nothing about different groups being
    exchangeable with each other.
    """
    note = f" {calibrated_at_note}" if calibrated_at_note else ""
    return (
        "This guarantee holds only if calibration and live traffic are exchangeable "
        f"(informally: live prompts look like a random draw from the same population "
        f"{population}).{note} If your serving workload shifts "
        "(new task type, longer documents, a different model), recalibrate on a fresh "
        "representative batch -- the guarantee does not self-update."
    )
