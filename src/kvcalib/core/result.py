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


class GroupCalibrationResult(BaseModel):
    """One group's own calibration outcome from a group-conditional method.

    Analysis/reporting only: nothing about `risk_controlled_cache()` reads this --
    see `render_group_guarantee`.
    """

    group: str
    n_group: int
    calibrated_budget: int
    guarantee: str
    risk_curve: list[RiskCurvePoint]
    fell_back_to_max_budget: bool
    fell_back_to_global: bool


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
    group_results: dict[str, GroupCalibrationResult] | None = None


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

    In the fallback case, the caveat leads rather than trails: the corrected-risk
    theorem still technically covers the fallback budget (assuming the achievability
    condition CRC requires), so "expected loss <= alpha" is not literally false here
    -- but nothing about *this* calibration set demonstrated it below alpha at a
    smaller budget, and a reader parsing the sentence left-to-right should not come
    away thinking this budget was verified the same way a non-fallback one was.
    Putting an unconditional-sounding claim first and the caveat afterward invites
    exactly that misreading, so the fallback branch states the caveat up front.
    """
    calibrated_on = (
        f"Calibrated on n={n_calibration} prompts on {calibrated_at.date().isoformat()} "
        f"using the {backend} backend."
    )
    if fell_back_to_max_budget:
        text = (
            f"No budget in the provided grid was demonstrably certified at alpha={alpha:.4g}; "
            f"returning the least-aggressive (largest) budget in the grid ({budget} tokens) as a "
            f"conservative fallback, because no smaller budget could be shown to satisfy the "
            f"target risk with this calibration set. Consider a larger calibration set, a wider "
            f"budget grid, or a larger alpha. The underlying guarantee -- expected {loss_fn} "
            f"accuracy loss from evicting to budget={budget} tokens is <= {alpha:.4g} -- still "
            f"applies to this fallback budget by construction, assuming calibration and live "
            f"traffic are exchangeable. {calibrated_on}"
        )
    else:
        text = (
            f"Expected {loss_fn} accuracy loss from evicting to budget={budget} tokens is "
            f"<= {alpha:.4g}, assuming calibration and live traffic are exchangeable. {calibrated_on}"
        )
    return text + " " + exchangeability_caveat()


def render_group_guarantee(
    *,
    group: str,
    group_by: str,
    backend: str,
    loss_fn: str,
    alpha: float,
    budget: int,
    n_group: int,
    n_min: int,
    pooled_budget: int,
    calibrated_at: datetime,
    fell_back_to_max_budget: bool,
    fell_back_to_global: bool,
) -> str:
    """Render the guarantee string for one group of a group-conditional calibration.

    Every branch states, in the sentence itself, that this is an analysis/reporting
    result: `Calibrator.risk_controlled_cache()` does not route live requests to
    their group's own budget -- it always serves the pooled `calibrated_budget`,
    regardless of which group produced this text. Making that explicit in the
    non-fallback branch too (not just the fallback one) is deliberate: a genuine,
    tighter per-group number is exactly the case most likely to be misread as "what
    gets served for this group" if the caveat were only attached to the fallback
    case.
    """
    calibrated_on = (
        f"Calibrated on n_group={n_group} prompts (group {group_by}={group!r}) on "
        f"{calibrated_at.date().isoformat()} using the {backend} backend."
    )
    not_served_caveat = (
        f"Analysis/reporting only: this is what COULD be certified for group "
        f"{group_by}={group!r} specifically; it is not currently what gets served at "
        f"deploy time for prompts in this group -- risk_controlled_cache() still serves "
        f"the single pooled calibrated_budget={pooled_budget} regardless of group. "
        f"Per-group routing at serve time is not implemented as of Phase 3."
    )
    # Scopes the shared exchangeability caveat to this group's own calibration prompts,
    # not the pooled population -- a per-group guarantee only assumes this group's own
    # calibration prompts are exchangeable with this group's own future live traffic; it
    # says nothing about different groups being exchangeable with each other or drawn
    # from a shared population.
    group_population = (
        f"this group's ({group_by}={group!r}) own calibration prompts were drawn from -- "
        f"not the pooled population across all groups"
    )
    if fell_back_to_global:
        text = (
            f"Group {group_by}={group!r} has n_group={n_group} calibration prompts, below "
            f"the n_min={n_min} floor required to support its own guarantee at alpha="
            f"{alpha:.4g}; falling back to the pooled (marginal, not group-conditional) "
            f"guarantee instead of fabricating a per-group number. The pooled guarantee -- "
            f"expected {loss_fn} accuracy loss from evicting to budget={budget} tokens is "
            f"<= {alpha:.4g} -- still applies, assuming calibration and live traffic are "
            f"exchangeable across the pooled population, but it is not specific to this "
            f"group. This fallback budget is the same value risk_controlled_cache() already "
            f"serves. {calibrated_on}"
        )
        return text + " " + exchangeability_caveat()
    elif fell_back_to_max_budget:
        text = (
            f"No budget in the provided grid was demonstrably certified at alpha={alpha:.4g} "
            f"for group {group_by}={group!r}; returning the least-aggressive (largest) budget "
            f"in the grid ({budget} tokens) as a conservative fallback for this group. The "
            f"underlying guarantee -- expected {loss_fn} accuracy loss from evicting to "
            f"budget={budget} tokens is <= {alpha:.4g} for this group -- still applies by "
            f"construction, assuming this group's own calibration prompts are exchangeable "
            f"with this group's own future live traffic (not that different groups are "
            f"exchangeable with each other). {not_served_caveat} {calibrated_on}"
        )
    else:
        text = (
            f"Expected {loss_fn} accuracy loss from evicting to budget={budget} tokens is <= "
            f"{alpha:.4g} for group {group_by}={group!r} specifically, assuming this group's "
            f"own calibration prompts are exchangeable with this group's own future live "
            f"traffic (not that different groups are exchangeable with each other). "
            f"{not_served_caveat} {calibrated_on}"
        )
    return text + " " + exchangeability_caveat(population=group_population)
