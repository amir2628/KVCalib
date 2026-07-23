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
from typing import Hashable

import numpy as np

from kvcalib.core.validation import minimum_calibration_size


@dataclass(frozen=True)
class RiskCurveEntry:
    """One point on the calibration risk curve, at a single candidate budget."""

    budget: int
    raw_risk: float
    corrected_risk: float


@dataclass(frozen=True)
class GroupOutcome:
    """One group's own outcome from a Mondrian-style group-conditional selection.

    `fell_back_to_global` (this group had too few calibration prompts to support its
    own guarantee, so it inherits the pooled/global outcome as-is) is distinct from
    `fell_back_to_max` (this group -- or the pooled set -- had enough data, but no
    budget in the grid was demonstrably certified, so CRC itself fell back to
    lambda_max). A group can have `fell_back_to_global=True` without
    `fell_back_to_max` being true of its own data at all, since it never ran its own
    selection.
    """

    group: Hashable
    n_group: int
    selected_budget: int
    selected_index: int
    fell_back_to_max: bool
    fell_back_to_global: bool
    risk_curve: list[RiskCurveEntry]


@dataclass(frozen=True)
class RiskControlOutcome:
    """Result of running a `RiskControlMethod` over a budget grid.

    The top-level fields are always the *pooled* (marginal, all-groups-combined)
    result -- this is what a plain `ConformalRiskControl` returns, and it is also
    what a group-conditional method uses both as the underpopulated-group fallback
    and to keep `Calibrator.calibrated_budget` meaningful without any change to its
    type. `group_outcomes` is `None` for methods with no group concept, and a
    `{group: GroupOutcome}` mapping for group-conditional methods.
    """

    selected_budget: int
    selected_index: int
    fell_back_to_max: bool
    risk_curve: list[RiskCurveEntry]
    group_outcomes: dict[Hashable, GroupOutcome] | None = None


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
        groups: list[Hashable] | None = None,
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
        groups : list[Hashable] | None
            One group label per calibration prompt (same order as `losses` rows).
            Ignored by methods with no group concept (e.g. plain CRC); required by
            group-conditional methods (e.g. `MondrianRiskControl`).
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
        groups: list[Hashable] | None = None,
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


class MondrianRiskControl(RiskControlMethod):
    """Mondrian-style group-conditional risk control (Vovk, Gammerman & Shafer,
    "Algorithmic Learning in a Random World," 2005): calibrate a separate budget per
    group, requiring only within-group exchangeability, rather than one budget
    calibrated against the pooled population.

    This is not free: each group's own CRC application needs its own calibration
    sample large enough to clear `minimum_calibration_size(alpha, bound)`. A group
    below that floor does not get a degenerate or fabricated per-group guarantee --
    it falls back to the pooled/global outcome (computed over all groups combined),
    which is a real, valid, but weaker *marginal* guarantee, not a group-conditional
    one. `GroupOutcome.fell_back_to_global` marks exactly this.

    Scope note (analysis/reporting only, as of Phase 3): this class only changes
    what gets *calibrated and reported* per group. It does not change what gets
    *served*. `Calibrator.risk_controlled_cache()` still returns a single press
    configured at the pooled `calibrated_budget`, regardless of which group a live
    prompt would fall into -- there is no group-assignment step in the serving path
    (`RiskControlledCache.compress()`) to route a request to its own group's budget.
    Wiring per-group budgets into serving is a candidate for a later phase (routing
    a live prompt to its group, e.g. via request metadata or a task classifier, is a
    separate problem from calibrating the per-group numbers computed here) and is
    deliberately not implied or silently assumed by this implementation.
    """

    def __init__(self, group_by: str, base_method: RiskControlMethod | None = None):
        self.group_by = group_by
        self._base = base_method or ConformalRiskControl()

    def select(
        self,
        budget_grid: list[int],
        losses: np.ndarray,
        alpha: float,
        bound: float = 1.0,
        groups: list[Hashable] | None = None,
    ) -> RiskControlOutcome:
        if groups is None:
            raise ValueError("MondrianRiskControl requires `groups` (one label per calibration prompt)")
        losses = np.asarray(losses, dtype=float)
        if len(groups) != losses.shape[0]:
            raise ValueError(
                f"groups must have one label per calibration prompt: got {len(groups)} labels "
                f"for {losses.shape[0]} prompts"
            )

        pooled = self._base.select(budget_grid, losses, alpha, bound=bound)
        n_min = minimum_calibration_size(alpha, bound)

        group_outcomes: dict[Hashable, GroupOutcome] = {}
        for group in sorted(set(groups), key=str):
            idx = [i for i, g in enumerate(groups) if g == group]
            n_group = len(idx)
            if n_group < n_min:
                group_outcomes[group] = GroupOutcome(
                    group=group,
                    n_group=n_group,
                    selected_budget=pooled.selected_budget,
                    selected_index=pooled.selected_index,
                    fell_back_to_max=pooled.fell_back_to_max,
                    fell_back_to_global=True,
                    risk_curve=pooled.risk_curve,
                )
                continue
            group_result = self._base.select(budget_grid, losses[idx], alpha, bound=bound)
            group_outcomes[group] = GroupOutcome(
                group=group,
                n_group=n_group,
                selected_budget=group_result.selected_budget,
                selected_index=group_result.selected_index,
                fell_back_to_max=group_result.fell_back_to_max,
                fell_back_to_global=False,
                risk_curve=group_result.risk_curve,
            )

        return RiskControlOutcome(
            selected_budget=pooled.selected_budget,
            selected_index=pooled.selected_index,
            fell_back_to_max=pooled.fell_back_to_max,
            risk_curve=pooled.risk_curve,
            group_outcomes=group_outcomes,
        )
