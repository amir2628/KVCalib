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
