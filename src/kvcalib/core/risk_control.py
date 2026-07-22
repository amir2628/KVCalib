"""Threshold-selection algorithms for turning a calibration risk curve into a budget.

Implements Conformal Risk Control (CRC), following Angelopoulos, Bates, Fisch, Lei &
Schuster, "Conformal Risk Control" (arXiv:2208.02814). CRC generalizes split conformal
prediction to control the expected value of any bounded, monotone loss: for an
exchangeable sequence of non-increasing, right-continuous loss functions
L_1, ..., L_{n+1} : Lambda -> (-inf, B], the corrected empirical risk

    R_hat(lambda) = (n / (n + 1)) * mean_i L_i(lambda) + B / (n + 1)

and lambda_hat = inf{lambda : R_hat(lambda) <= alpha} (or lambda_max if that set is
empty) satisfies E[L_{n+1}(lambda_hat)] <= alpha exactly, for any finite n, with no
distributional assumption beyond exchangeability of the L_i.

Here, Lambda is the cache budget grid: larger budget means less eviction, and the loss
(task-accuracy degradation) is assumed non-increasing in budget -- i.e. budget plays
the role of CRC's lambda directly, ordered ascending rather than descending. The
monotonicity assumption is checked empirically before this module is trusted; see
`kvcalib.core.validation`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RiskCurveEntry:
    """One point on the calibration risk curve, at a single candidate budget."""

    budget: int
    raw_risk: float
    corrected_risk: float


@dataclass(frozen=True)
class RiskControlOutcome:
    """Result of running a `RiskControlMethod` over a budget grid."""

    selected_budget: int
    selected_index: int
    fell_back_to_max: bool
    risk_curve: list[RiskCurveEntry]


class RiskControlMethod(ABC):
    """Interface for budget-selection procedures with a risk guarantee.

    Kept abstract (rather than inlining CRC directly into the calibrator) so that
    Phase 3's group-conditional generalization can be added as a second
    implementation of this interface without changing the public `Calibrator` API.
    """

    @abstractmethod
    def select(
        self,
        budget_grid: list[int],
        losses: np.ndarray,
        alpha: float,
        bound: float = 1.0,
    ) -> RiskControlOutcome:
        """Select a budget from `budget_grid` controlling risk at level `alpha`.

        Parameters
        ----------
        budget_grid : list[int]
            Candidate budgets, ascending, strictly increasing.
        losses : np.ndarray
            Shape (n_calibration, len(budget_grid)). `losses[i, k]` is the per-prompt
            loss for calibration prompt `i` at `budget_grid[k]`, bounded in [0, bound].
        alpha : float
            Target risk level, in (0, 1).
        bound : float
            Almost-sure upper bound B on the loss.
        """
        raise NotImplementedError


class ConformalRiskControl(RiskControlMethod):
    """CRC threshold selection (arXiv:2208.02814, Theorem 2.1)."""

    def select(
        self,
        budget_grid: list[int],
        losses: np.ndarray,
        alpha: float,
        bound: float = 1.0,
    ) -> RiskControlOutcome:
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        if list(budget_grid) != sorted(budget_grid) or len(set(budget_grid)) != len(budget_grid):
            raise ValueError("budget_grid must be strictly increasing")
        losses = np.asarray(losses, dtype=float)
        if losses.ndim != 2 or losses.shape[1] != len(budget_grid):
            raise ValueError(
                f"losses must have shape (n_calibration, {len(budget_grid)}), got {losses.shape}"
            )
        n = losses.shape[0]
        if n < 1:
            raise ValueError("losses must contain at least one calibration prompt")
        if np.any(losses < 0) or np.any(losses > bound):
            raise ValueError(f"losses must lie in [0, {bound}]")

        raw_risk = losses.mean(axis=0)
        corrected_risk = (n / (n + 1)) * raw_risk + bound / (n + 1)

        feasible = np.flatnonzero(corrected_risk <= alpha)
        fell_back_to_max = feasible.size == 0
        selected_index = int(feasible[0]) if not fell_back_to_max else len(budget_grid) - 1

        risk_curve = [
            RiskCurveEntry(budget=b, raw_risk=float(r), corrected_risk=float(c))
            for b, r, c in zip(budget_grid, raw_risk, corrected_risk)
        ]
        return RiskControlOutcome(
            selected_budget=budget_grid[selected_index],
            selected_index=selected_index,
            fell_back_to_max=fell_back_to_max,
            risk_curve=risk_curve,
        )
