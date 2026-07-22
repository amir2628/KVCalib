# Negative controls

Both of these are run on real model output in
`tests/coverage_validation/test_negative_controls.py` (`pytest tests/coverage_validation -m gpu`),
not simulated -- see `examples/negative_control_demo.py` for a fast, synthetic
walkthrough of the same control flow without GPU cost.

## Broken monotonicity

**Setup**: take the real, measured H2O/exact-match/`multifieldqa_en` loss matrix (the
one behind `docs/monotonicity_reports/h2o_exact_match.md`) and independently permute
each prompt's own budget-to-loss assignment. This keeps every individual measured
loss value real; it only shuffles which budget each prompt's row attributes it to,
which is enough to break the population-level (mean-curve) monotonicity the real data
satisfies.

**Result**:

- The corrupted mean curve shows real violations: loss increases from budget 64 to
  128 (+0.051), from 128 to 256 (+0.128), and from 512 to 1024 (+0.077).
- `Calibrator.fit()`, run against this corrupted data through the actual production
  code path (a replayed `Backend`/`generate_with_budget`, not a mocked-out
  monotonicity check), raised `MonotonicityViolationError` and refused to produce a
  calibrated budget or a guarantee string.

**Conclusion**: the mandatory monotonicity check (Sec. 4.3 step 3) does what it's
for -- given a genuinely broken curve, it refuses rather than silently returning a
number.

## Broken exchangeability

**Setup**: calibrate on `multifieldqa_en` (single document, single-hop QA, restricted
to documents that fit in the budget grid's range, per the monotonicity report) at
alpha=0.80. Then, without recalibrating, measure the *realized* mean loss of that same
calibrated budget on `hotpotqa` (multi-document, multi-hop QA, truncated to the same
4096-token grid ceiling -- a harder task over longer, and here more heavily cut,
documents). This is a real, not contrived, distribution shift: different reasoning
pattern, different document structure, and a document-length regime this
backend/budget was never calibrated against.

**Why alpha=0.80, not a smaller value**: an earlier version of this control used
alpha=0.10, which falls back to the largest budget in the grid (4096, i.e.
essentially no eviction), because this model's own baseline inaccuracy on
`multifieldqa_en` (~0.56 even with *no* eviction -- see
`docs/monotonicity_reports/h2o_exact_match.md`) already exceeds 0.10 at every budget
in the grid. Measuring that fallback budget on `hotpotqa` mostly demonstrated "this
model is worse at hotpotqa than at multifieldqa_en, period" -- since a fallback
budget is never selected *because* it was shown safe, there was no real eviction
decision in effect for the distribution shift to actually invalidate. **Any alpha
choice for this control must select a genuinely compressed budget, not a
fallback-to-max one, or the control doesn't exercise the thing this project
calibrates.** `tests/coverage_validation/test_negative_controls.py` now asserts
`not outcome.fell_back_to_max` for exactly this reason, so a future change that
silently drifts back to a fallback-budget alpha fails loudly instead of quietly
reporting a weaker result.

**Result**:

| | value |
|---|---|
| Calibrated on | `multifieldqa_en` |
| Target alpha | 0.80 |
| Calibrated budget | **1024** (a genuine, non-fallback selection -- roughly 75% eviction relative to the 4096-token grid ceiling) |
| Tested on | `hotpotqa` |
| Realized loss on `hotpotqa` at that budget | **0.867** |
| Guarantee broken as expected | **Yes** -- 0.867 > 0.80 |

**Conclusion**: a budget calibrated on one population -- including one that
represents real, non-trivial compression, not just "no eviction happened to be
safe" -- provides no guarantee on a different one. This is exactly the failure mode
`docs/understanding_the_guarantee.md` describes, and exactly why Phase 2's drift
monitor exists: nothing in Phase 1 detects this at serve time on its own.
