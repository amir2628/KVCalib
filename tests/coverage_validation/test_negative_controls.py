"""Negative controls (Sec. 7.2): deliberately violate CRC's assumptions and confirm
KVCalib behaves honestly -- refusing to calibrate, or measurably failing to hold the
target risk -- rather than silently returning a guarantee that no longer applies.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from kvcalib import CalibrationPrompt, Calibrator
from kvcalib.backends import H2OBackend
from kvcalib.core.risk_control import ConformalRiskControl
from kvcalib.core.validation import MonotonicityViolationError, monotonicity_check
from kvcalib.monitor.aci import ACIDriftMonitor, GuaranteeInvalidatedError

from .pilot_task import compute_or_load_loss_matrix
from .test_known_task import BUDGET_GRID, MAX_DOC_TOKENS, MODEL_ID, N_PROMPTS, model_and_tokenizer  # noqa: F401

pytestmark = pytest.mark.gpu

N_HOTPOTQA = 60
# Truncated to the budget grid's own ceiling (not 1200, used in an earlier version of
# this test) so that a *compressed* budget selected on multifieldqa_en (e.g. 1024 out
# of a much larger available document) represents real eviction on hotpotqa too. At
# 1200, budget=1024 would only evict ~15% of an already-truncated hotpotqa document --
# barely eviction at all -- which is deliberate truncation as part of the shift, not a
# confound, but it also meant the control below could pick an alpha whose calibrated
# budget was 4096 (no eviction) and still "pass": the realized loss gap it measured
# was really "this model is worse at hotpotqa, period," not "a specific compression
# level that was safe on one workload became unsafe on another." Both this larger
# max_doc_tokens and the ALPHA choice below (which must select a genuinely compressed
# budget, not the fallback-to-max one) exist to keep this control honest.
HOTPOTQA_MAX_DOC_TOKENS = 4096
REPORT_PATH = Path(__file__).parent / "_cache" / "negative_controls_report.json"


class _ReplayBackend:
    name = "h2o-replay"

    def apply(self, model, budget, context_length):
        raise AssertionError("apply() should not be reached; generate_with_budget is replayed from real data")


def _break_monotonicity(losses: np.ndarray, seed: int) -> np.ndarray:
    """Independently permute each row's budget-loss assignment.

    Uses the real, measured per-prompt losses -- only which budget each value is
    attributed to is shuffled -- so this is a labeled synthetic corruption of real
    measurements, not a fabricated loss curve.
    """
    rng = np.random.default_rng(seed)
    broken = losses.copy()
    for i in range(broken.shape[0]):
        rng.shuffle(broken[i])
    return broken


def test_monotonicity_check_refuses_on_broken_curve(model_and_tokenizer, monkeypatch):
    model, tokenizer = model_and_tokenizer
    losses, records = compute_or_load_loss_matrix(
        task_name="multifieldqa_en",
        model=model,
        tokenizer=tokenizer,
        backend=H2OBackend(),
        budget_grid=BUDGET_GRID,
        n=N_PROMPTS,
        max_doc_tokens=MAX_DOC_TOKENS,
        require_full_context=True,
    )
    broken = _break_monotonicity(losses, seed=1)
    report = monotonicity_check(BUDGET_GRID, broken)
    assert not report.passed, "test setup should have produced a broken population-level curve"

    budget_index = {b: k for k, b in enumerate(BUDGET_GRID)}
    prompts = [CalibrationPrompt(prompt=f"replay-{i}", reference_answer="ref") for i in range(len(records))]

    def fake_generate(model, tokenizer, backend, budget, prompt, max_new_tokens=32):
        i = int(prompt.split("-")[1])
        k = budget_index[budget]
        return "ref" if broken[i, k] == 0.0 else "wrong"

    monkeypatch.setattr("kvcalib.runtime.generation.generate_with_budget", fake_generate)
    calibrator = Calibrator(alpha=0.2, backend=_ReplayBackend())
    with pytest.raises(MonotonicityViolationError):
        calibrator.fit(prompts, model=object(), budget_grid=BUDGET_GRID, tokenizer=object())

    REPORT_PATH.parent.mkdir(exist_ok=True)
    existing = json.loads(REPORT_PATH.read_text()) if REPORT_PATH.exists() else {}
    existing["broken_monotonicity"] = {
        "mean_curve_violations": report.mean_curve_violations,
        "per_prompt_violation_rate": report.per_prompt_violation_rate,
        "refused": True,
    }
    REPORT_PATH.write_text(json.dumps(existing, indent=2))


def test_broken_exchangeability_exceeds_target_risk(model_and_tokenizer):
    model, tokenizer = model_and_tokenizer
    source_losses, _ = compute_or_load_loss_matrix(
        task_name="multifieldqa_en",
        model=model,
        tokenizer=tokenizer,
        backend=H2OBackend(),
        budget_grid=BUDGET_GRID,
        n=N_PROMPTS,
        max_doc_tokens=MAX_DOC_TOKENS,
        require_full_context=True,
    )
    shifted_losses, _ = compute_or_load_loss_matrix(
        task_name="hotpotqa",
        model=model,
        tokenizer=tokenizer,
        backend=H2OBackend(),
        budget_grid=BUDGET_GRID,
        n=N_HOTPOTQA,
        max_doc_tokens=HOTPOTQA_MAX_DOC_TOKENS,
        require_full_context=False,
    )

    # alpha=0.10 (used in an earlier version of this test) falls back to the largest
    # grid budget (4096, i.e. essentially no eviction) on multifieldqa_en, because
    # this model's own baseline inaccuracy there (~0.56 even with no eviction --
    # see docs/monotonicity_reports/h2o_exact_match.md) already exceeds 0.10 at every
    # budget. Testing that fallback budget on hotpotqa would mostly demonstrate "this
    # model is worse at hotpotqa than at multifieldqa_en, period," not "a specific
    # compression level that was safe on one workload becomes unsafe on another" --
    # since a fallback budget was never actually chosen *because* it was safe, there's
    # no real eviction decision in effect for the shift to invalidate. alpha=0.80
    # selects budget=1024, a genuine ~75% eviction relative to the 4096-token grid
    # ceiling, so the assertion below on `fell_back_to_max` guards against silently
    # regressing to a fallback-budget alpha in the future.
    alpha = 0.80
    outcome = ConformalRiskControl().select(BUDGET_GRID, source_losses, alpha)
    assert not outcome.fell_back_to_max, (
        f"alpha={alpha} must select a genuinely compressed budget (not a fallback to "
        f"the grid's largest budget) for this control to test anything meaningful -- "
        f"see the comment above this line"
    )
    assert outcome.selected_budget < max(BUDGET_GRID)
    realized_on_shift = float(shifted_losses[:, outcome.selected_index].mean())

    REPORT_PATH.parent.mkdir(exist_ok=True)
    existing = json.loads(REPORT_PATH.read_text()) if REPORT_PATH.exists() else {}
    existing["broken_exchangeability"] = {
        "calibrated_on": "multifieldqa_en",
        "tested_on": "hotpotqa",
        "alpha": alpha,
        "calibrated_budget": outcome.selected_budget,
        "fell_back_to_max_budget": outcome.fell_back_to_max,
        "realized_loss_on_shifted_distribution": realized_on_shift,
        "guarantee_broken_as_expected": realized_on_shift > alpha,
    }
    REPORT_PATH.write_text(json.dumps(existing, indent=2))

    assert realized_on_shift > alpha, (
        "expected the calibrated (compressed) budget to measurably exceed alpha on a "
        "distribution it was never calibrated on -- if this doesn't hold, either the "
        "two tasks aren't different enough or the model isn't sensitive enough to "
        "eviction on either to make this a meaningful negative control"
    )


def _replay(monitor: ACIDriftMonitor, per_prompt_losses: np.ndarray) -> tuple[int | None, list[dict]]:
    """Feed a real per-prompt loss vector, in its stored (real sampling) order,
    through `monitor` one prompt at a time. Returns (trip_step, trace) -- trip_step
    is the 1-indexed round `GuaranteeInvalidatedError` was raised at, or None if the
    whole vector was consumed without raising."""
    trace = []
    for loss in per_prompt_losses:
        try:
            state = monitor.update(float(loss))
        except GuaranteeInvalidatedError as e:
            trace.append({"step": e.state.step, "alpha_t": e.state.alpha_t, "raised": True})
            return e.state.step, trace
        trace.append({"step": state.step, "alpha_t": state.alpha_t, "raised": False})
    return None, trace


def test_drift_monitor_flags_broken_exchangeability(model_and_tokenizer):
    """Phase 2 step 5: replay the same real multifieldqa_en -> hotpotqa shift the
    broken-exchangeability control above already establishes through
    `ACIDriftMonitor`, live-traffic-style (one prompt at a time), and confirm it
    actually distinguishes the shift from ordinary per-prompt noise: it must not
    raise on the in-distribution (calibration-consistent) replay, and must raise on
    the shifted one.
    """
    model, tokenizer = model_and_tokenizer
    source_losses, _ = compute_or_load_loss_matrix(
        task_name="multifieldqa_en",
        model=model,
        tokenizer=tokenizer,
        backend=H2OBackend(),
        budget_grid=BUDGET_GRID,
        n=N_PROMPTS,
        max_doc_tokens=MAX_DOC_TOKENS,
        require_full_context=True,
    )
    shifted_losses, _ = compute_or_load_loss_matrix(
        task_name="hotpotqa",
        model=model,
        tokenizer=tokenizer,
        backend=H2OBackend(),
        budget_grid=BUDGET_GRID,
        n=N_HOTPOTQA,
        max_doc_tokens=HOTPOTQA_MAX_DOC_TOKENS,
        require_full_context=False,
    )

    alpha = 0.80
    outcome = ConformalRiskControl().select(BUDGET_GRID, source_losses, alpha)
    assert not outcome.fell_back_to_max, "same genuine-compression guard as the control above"
    budget_index = outcome.selected_index

    # In-distribution replay: the calibration set's own per-prompt losses at the
    # calibrated budget, fed live-traffic-style. Must not raise -- this is exactly
    # the traffic the budget was calibrated to satisfy alpha on.
    in_control_monitor = ACIDriftMonitor(target_alpha=alpha)
    in_control_trip, in_control_trace = _replay(in_control_monitor, source_losses[:, budget_index])

    # Shifted replay: a *fresh* monitor (representing "the monitor attached at deploy
    # time, watching hotpotqa-shaped live traffic arrive at the multifieldqa_en-
    # calibrated budget"), fed hotpotqa's real per-prompt losses at the same budget.
    shifted_monitor = ACIDriftMonitor(target_alpha=alpha)
    shifted_trip, shifted_trace = _replay(shifted_monitor, shifted_losses[:, budget_index])

    # Reference point: the first round after which the naive cumulative mean loss
    # exceeds alpha and does not dip back below it again for the rest of the replay
    # -- i.e. the earliest point raw data alone makes the drift "visible", without
    # any smoothing. Computed for comparison/reporting only, not asserted against the
    # monitor's own trip step (see docs/negative_controls.md for why: the same
    # statistic is also transiently above alpha for the first 24 rounds of the
    # in-control replay, from small-sample noise alone, so "as early as the naive
    # statistic" is not a bar a non-false-alarming monitor can clear here).
    shifted = np.asarray(shifted_losses[:, budget_index], dtype=float)
    cum_mean = np.cumsum(shifted) / np.arange(1, len(shifted) + 1)
    naive_visible_step = next(
        (i + 1 for i in range(len(cum_mean)) if np.all(cum_mean[i:] > alpha)), None
    )

    REPORT_PATH.parent.mkdir(exist_ok=True)
    existing = json.loads(REPORT_PATH.read_text()) if REPORT_PATH.exists() else {}
    existing["drift_monitor"] = {
        "calibrated_on": "multifieldqa_en",
        "tested_on": "hotpotqa",
        "alpha": alpha,
        "calibrated_budget": outcome.selected_budget,
        "gamma": shifted_monitor.gamma,
        "drift_margin": shifted_monitor.drift_margin,
        "in_control_replay": {
            "n": int(source_losses.shape[0]),
            "raised": in_control_trip is not None,
            "trip_step": in_control_trip,
        },
        "shifted_replay": {
            "n": int(shifted_losses.shape[0]),
            "raised": shifted_trip is not None,
            "trip_step": shifted_trip,
        },
        "naive_cumulative_mean_durably_exceeds_alpha_at_step": naive_visible_step,
    }
    REPORT_PATH.write_text(json.dumps(existing, indent=2))

    assert in_control_trip is None, (
        "the monitor must not flag the calibration-consistent (in-distribution) "
        "replay -- if this raises, the monitor is too trigger-happy to be useful"
    )
    assert shifted_trip is not None, (
        "the monitor must flag the real, measured multifieldqa_en -> hotpotqa shift "
        "within the replayed stream -- if this doesn't raise, it isn't detecting a "
        "distribution shift this project already knows breaks the guarantee"
    )
    assert shifted_trip < shifted_losses.shape[0], "must fire before the stream is exhausted"
