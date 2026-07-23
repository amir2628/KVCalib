"""`Calibrator`: the Phase 1 public API tying backend + loss + CRC together."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from kvcalib.backends.base import Backend
from kvcalib.core.result import (
    CalibrationResult,
    GroupCalibrationResult,
    RiskCurvePoint,
    render_group_guarantee,
    render_guarantee,
)
from kvcalib.core.risk_control import ConformalRiskControl, RiskControlMethod
from kvcalib.core.types import CalibrationPrompt
from kvcalib.core.validation import (
    MonotonicityViolationError,
    check_minimum_calibration_size,
    minimum_calibration_size,
    monotonicity_check,
)
from kvcalib.losses.exact_match import ExactMatchLoss
from kvcalib.persistence.state_store import hash_calibration_set, load_state, save_state

_METHODS: dict[str, type[RiskControlMethod]] = {"crc": ConformalRiskControl}


class Calibrator:
    """Calibrates a cache budget with a finite-sample accuracy-loss guarantee.

    See `docs/understanding_the_guarantee.md` for what the resulting guarantee does
    and does not mean.
    """

    def __init__(
        self,
        alpha: float,
        backend: Backend,
        method: str | RiskControlMethod = "crc",
        loss: Any = None,
        monotonicity_tolerance: float = 1e-9,
    ):
        self.alpha = alpha
        self.backend = backend
        self.loss = loss or ExactMatchLoss()
        if isinstance(method, RiskControlMethod):
            self._method = method
            self.method_name = getattr(method, "name", type(method).__name__)
        else:
            if method not in _METHODS:
                raise ValueError(f"Unknown risk control method {method!r}; expected one of {list(_METHODS)}")
            self.method_name = method
            self._method = _METHODS[method]()
        self._monotonicity_tolerance = monotonicity_tolerance
        self._result: CalibrationResult | None = None

    @property
    def calibrated_budget(self) -> int:
        self._require_fitted()
        assert self._result is not None
        return self._result.calibrated_budget

    @property
    def guarantee(self) -> str:
        self._require_fitted()
        assert self._result is not None
        return self._result.guarantee

    @property
    def result(self) -> CalibrationResult:
        self._require_fitted()
        assert self._result is not None
        return self._result

    def _require_fitted(self) -> None:
        if self._result is None:
            raise RuntimeError("Calibrator has not been fit yet; call .fit() or .load() first")

    def fit(
        self,
        calibration_set: list[CalibrationPrompt],
        model: Any,
        budget_grid: list[int],
        tokenizer: Any = None,
        max_new_tokens: int = 32,
    ) -> CalibrationResult:
        budget_grid = sorted(budget_grid)
        n = len(calibration_set)
        bound = getattr(self.loss, "bound", 1.0)
        check_minimum_calibration_size(n, self.alpha, bound)

        losses = self._measure_losses(calibration_set, model, tokenizer, budget_grid, max_new_tokens)

        report = monotonicity_check(budget_grid, losses, tolerance=self._monotonicity_tolerance)
        if not report.passed:
            raise MonotonicityViolationError(
                f"Empirical loss is not non-increasing in budget for backend="
                f"{self.backend.name!r}, loss={self.loss.name!r}: mean-curve violations "
                f"{report.mean_curve_violations}. This backend/loss/task combination "
                f"cannot be trusted with CRC as-is; see docs/monotonicity_reports."
            )

        group_by = getattr(self._method, "group_by", None)
        groups = None
        if group_by is not None:
            groups = []
            for i, prompt in enumerate(calibration_set):
                if group_by not in prompt.metadata:
                    raise ValueError(
                        f"Calibration prompt at index {i} is missing metadata[{group_by!r}], "
                        f"required by group-conditional method {self.method_name!r}. Every "
                        f"calibration prompt must carry this key -- silently bucketing missing "
                        f"prompts together could hide a data-entry bug."
                    )
                groups.append(prompt.metadata[group_by])

        outcome = self._method.select(budget_grid, losses, self.alpha, bound=bound, groups=groups)

        calibrated_at = datetime.now(timezone.utc)
        guarantee = render_guarantee(
            backend=self.backend.name,
            loss_fn=self.loss.name,
            alpha=self.alpha,
            budget=outcome.selected_budget,
            n_calibration=n,
            calibrated_at=calibrated_at,
            fell_back_to_max_budget=outcome.fell_back_to_max,
        )
        group_results = None
        if outcome.group_outcomes is not None:
            n_min = minimum_calibration_size(self.alpha, bound)
            group_results = {}
            for group, go in outcome.group_outcomes.items():
                group_key = str(group)
                group_results[group_key] = GroupCalibrationResult(
                    group=group_key,
                    n_group=go.n_group,
                    calibrated_budget=go.selected_budget,
                    guarantee=render_group_guarantee(
                        group=group_key,
                        group_by=group_by,
                        backend=self.backend.name,
                        loss_fn=self.loss.name,
                        alpha=self.alpha,
                        budget=go.selected_budget,
                        n_group=go.n_group,
                        n_min=n_min,
                        pooled_budget=outcome.selected_budget,
                        calibrated_at=calibrated_at,
                        fell_back_to_max_budget=go.fell_back_to_max,
                        fell_back_to_global=go.fell_back_to_global,
                    ),
                    risk_curve=[
                        RiskCurvePoint(budget=e.budget, empirical_loss=e.raw_risk, corrected_risk=e.corrected_risk)
                        for e in go.risk_curve
                    ],
                    fell_back_to_max_budget=go.fell_back_to_max,
                    fell_back_to_global=go.fell_back_to_global,
                )
        self._result = CalibrationResult(
            backend=self.backend.name,
            loss_fn=self.loss.name,
            alpha=self.alpha,
            calibrated_budget=outcome.selected_budget,
            n_calibration=n,
            guarantee=guarantee,
            calibrated_at=calibrated_at,
            risk_curve=[
                RiskCurvePoint(budget=e.budget, empirical_loss=e.raw_risk, corrected_risk=e.corrected_risk)
                for e in outcome.risk_curve
            ],
            fell_back_to_max_budget=outcome.fell_back_to_max,
            group_results=group_results,
            calibration_set_hash=hash_calibration_set(calibration_set),
        )
        return self._result

    def recalibrate(
        self,
        new_prompts: list[CalibrationPrompt],
        model: Any,
        budget_grid: list[int] | None = None,
        tokenizer: Any = None,
        max_new_tokens: int = 32,
    ) -> CalibrationResult:
        """Recompute `calibrated_budget` from a fresh prompt batch alone.

        Deliberately just calls `.fit()` again on `new_prompts` with the same
        `self.backend` -- there is no separate code path that touches backend
        internals, so recalibration can never require anything beyond a fresh prompt
        batch and the existing `Backend` interface.
        """
        if budget_grid is None:
            self._require_fitted()
            assert self._result is not None
            budget_grid = [p.budget for p in self._result.risk_curve]
        return self.fit(new_prompts, model, budget_grid, tokenizer=tokenizer, max_new_tokens=max_new_tokens)

    def _measure_losses(
        self,
        calibration_set: list[CalibrationPrompt],
        model: Any,
        tokenizer: Any,
        budget_grid: list[int],
        max_new_tokens: int,
    ) -> np.ndarray:
        from kvcalib.runtime.generation import generate_with_budget

        if tokenizer is None:
            from transformers import AutoTokenizer

            name_or_path = getattr(model, "name_or_path", None) or getattr(
                getattr(model, "config", None), "name_or_path", None
            )
            if name_or_path is None:
                raise ValueError("Could not infer a tokenizer from `model`; pass tokenizer=... explicitly")
            tokenizer = AutoTokenizer.from_pretrained(name_or_path)

        max_budget = max(budget_grid)
        losses = np.zeros((len(calibration_set), len(budget_grid)), dtype=float)
        for i, prompt in enumerate(calibration_set):
            # Computed once per prompt, reused as the no-eviction baseline for every
            # budget's loss call -- `MetricDegradationLoss` needs it; `ExactMatchLoss`
            # ignores it. `budget_grid` is sorted ascending, so max_budget is last.
            full_budget_generated = generate_with_budget(
                model, tokenizer, self.backend, max_budget, prompt.prompt, max_new_tokens=max_new_tokens
            )
            for k, budget in enumerate(budget_grid):
                generated = (
                    full_budget_generated
                    if budget == max_budget
                    else generate_with_budget(
                        model, tokenizer, self.backend, budget, prompt.prompt, max_new_tokens=max_new_tokens
                    )
                )
                losses[i, k] = self.loss(
                    generated, prompt.reference_answer, full_budget_generated=full_budget_generated
                )
        return losses

    def save(self, path: str | Path) -> None:
        self._require_fitted()
        assert self._result is not None
        save_state(self._result, path)

    @classmethod
    def load(
        cls,
        path: str | Path,
        backend: Backend | None = None,
        loss: Any = None,
        method: str | RiskControlMethod = "crc",
    ) -> "Calibrator":
        result = load_state(path)
        if backend is None:
            from kvcalib.backends import BACKEND_REGISTRY

            if result.backend not in BACKEND_REGISTRY:
                raise ValueError(
                    f"No registered backend named {result.backend!r}; pass backend=... explicitly"
                )
            backend = BACKEND_REGISTRY[result.backend]()
        if loss is None:
            from kvcalib.losses import LOSS_REGISTRY

            if result.loss_fn not in LOSS_REGISTRY:
                raise ValueError(f"No registered loss named {result.loss_fn!r}; pass loss=... explicitly")
            loss = LOSS_REGISTRY[result.loss_fn]()

        calibrator = cls(alpha=result.alpha, backend=backend, method=method, loss=loss)
        calibrator._result = result
        return calibrator

    def risk_controlled_cache(self):
        """Return a drop-in `kvpress`-compatible press at the calibrated budget."""
        from kvcalib.runtime.risk_controlled_cache import RiskControlledCache

        self._require_fitted()
        assert self._result is not None
        return RiskControlledCache(backend=self.backend, budget=self._result.calibrated_budget)
