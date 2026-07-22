"""Calibration output model and guarantee-text rendering."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel

from kvcalib.core.validation import exchangeability_caveat


class RiskCurvePoint(BaseModel):
    """One point on the calibration risk curve, kept for transparency/debugging."""

    budget: int
    empirical_loss: float
    corrected_risk: float


class CalibrationResult(BaseModel):
    """Everything needed to reproduce, audit, or re-render a calibration decision."""

    backend: str
    loss_fn: str
    alpha: float
    calibrated_budget: int
    n_calibration: int
    guarantee: str
    calibrated_at: datetime
    risk_curve: list[RiskCurvePoint]
    fell_back_to_max_budget: bool
    calibration_set_hash: str


def render_guarantee(
    *,
    backend: str,
    loss_fn: str,
    alpha: float,
    budget: int,
    n_calibration: int,
    calibrated_at: datetime,
    fell_back_to_max_budget: bool,
) -> str:
    """Render the guarantee string returned to the caller.

    Every returned string states its assumptions in plain language -- a bare budget
    number is never handed back without the exchangeability caveat attached, per the
    project's design constraints.
    """
    text = (
        f"Expected {loss_fn} accuracy loss from evicting to budget={budget} tokens is "
        f"<= {alpha:.4g}, assuming calibration and live traffic are exchangeable. "
        f"Calibrated on n={n_calibration} prompts on {calibrated_at.date().isoformat()} "
        f"using the {backend} backend."
    )
    if fell_back_to_max_budget:
        text += (
            " No budget in the provided grid was demonstrably certified at this alpha; "
            "this is the least-aggressive (largest) budget in the grid, returned "
            "because no smaller budget could be shown to satisfy the target risk with "
            "this calibration set. Consider a larger calibration set, a wider budget "
            "grid, or a larger alpha."
        )
    return text + " " + exchangeability_caveat()
