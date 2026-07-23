# Negative controls

All three are run on real model output in
`tests/coverage_validation/test_negative_controls.py` (`pytest tests/coverage_validation -m gpu`),
not simulated -- see `examples/negative_control_demo.py` for a fast, synthetic
walkthrough of the first two without GPU cost.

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

## Drift monitor (ACI)

Phase 2's drift monitor (`kvcalib.monitor.aci.ACIDriftMonitor`, Gibbs & Candès,
arXiv:2106.00170) exists precisely to catch the broken-exchangeability failure above
*at serve time*, from live traffic alone, without needing a held-out shifted dataset
prepared in advance. This control replays that same real
multifieldqa_en -> hotpotqa shift through the monitor, live-traffic-style (one
prompt's realized loss fed in at a time, in the real sampled order), and checks it
actually fires.

**Mechanism**: ACI tracks `alpha_t` online via `alpha_{t+1} = alpha_t + gamma * (alpha
- err_t)`, where `err_t` is each round's realized loss (normalized to [0, 1]) under
the fixed calibrated budget. `alpha_t` drifts down when realized risk runs above the
calibrated target and up when it runs below; `ACIDriftMonitor.update()` raises
`GuaranteeInvalidatedError` once `alpha_t` falls `drift_margin` below the calibrated
`target_alpha`, and keeps raising on every subsequent call until `.reset()` is
called explicitly (no silent self-healing just because `alpha_t` recovers). See
`src/kvcalib/monitor/aci.py` for the full derivation and parameter rationale.

**Setup**: same calibration as the broken-exchangeability control above --
`multifieldqa_en`, alpha=0.80, calibrated budget 1024 (a genuine, non-fallback
selection). Two independent replays, each a fresh `ACIDriftMonitor(target_alpha=0.80)`
with the default `gamma=0.1`, `drift_margin=0.25`:

- **In-control**: the same 39 `multifieldqa_en` calibration prompts' own real
  per-prompt losses at budget=1024, fed one at a time -- this is exactly the traffic
  the budget was calibrated to satisfy alpha on, so the monitor must *not* raise.
- **Shifted**: the 60 real `hotpotqa` prompts' per-prompt losses at the same
  budget=1024, fed one at a time -- this is the same shift the control above already
  showed breaks the guarantee (realized mean loss 0.867 > alpha=0.80), now presented
  as a live stream instead of a single aggregate number.

**Result**:

| | value |
|---|---|
| In-control replay (n=39) | did not raise, across all 39 rounds |
| Shifted replay (n=60) | raised `GuaranteeInvalidatedError` at round **28** of 60 |

**A naive alternative was checked and rejected**: the simplest possible online drift
signal -- flag as soon as the raw cumulative mean loss exceeds alpha -- durably
exceeds 0.80 by round 6 of the shifted replay (and never dips back below it
afterward), which looks like much faster detection. But run against the *in-control*
replay, that same naive statistic is **also** above 0.80 for rounds 1 through 24,
purely from small-sample noise (the first 10 of the 39 real in-control losses happen,
by chance, to all be misses) -- i.e. a naive running-mean trigger would have falsely
flagged 24 rounds of perfectly legitimate, calibration-consistent traffic before ever
seeing a single shifted prompt. Because both streams look statistically
indistinguishable that early by chance, no monitor that refuses to false-flag the
in-control replay can also fire by round 6 here -- "as early as raw data looks bad" and
"never false-flags legitimate traffic" are not simultaneously achievable at this
sample size and effect size. ACI's step-size-damped recursion is what buys the
no-false-flag property (confirmed above, across the full 39-round in-control replay),
at the cost of taking until round 28 -- under half of the 60-round shifted stream --
to accumulate enough evidence to flag confidently. See
`tests/coverage_validation/test_negative_controls.py::test_drift_monitor_flags_broken_exchangeability`
for the exact replay and `tests/coverage_validation/_cache/negative_controls_report.json`'s
`drift_monitor` key for the raw numbers (including the naive-statistic comparison
point) behind this table.

**Conclusion**: the monitor distinguishes the real, measured distribution shift from
ordinary per-prompt noise correctly in both directions -- silent on legitimate
traffic, and firing well before the shifted stream is exhausted -- which is the
property that actually matters for a serve-time monitor (a monitor that also fires on
in-control traffic is not useful regardless of how fast it reacts to real drift).
Firing earlier than round 28 was investigated and found to trade directly against
false-flagging legitimate traffic at this sample size, not a tuning oversight left on
the table.

**Known limitations.** `gamma=0.1` and `drift_margin=0.25` are empirically tuned and
validated against exactly **one** real replay, at exactly **one** calibrated alpha
(0.80) -- not derived from a formal false-alarm-rate guarantee the way CRC's own
`lambda_hat` selection is (Sec. 4.3; Angelopoulos et al.'s finite-sample bound holds
for *any* n given exchangeability, with no tuning knob to get wrong). This is the
same precise-guarantee-vs-heuristic distinction already drawn between H2O's own
submodular approximation-ratio guarantee and KVCalib's downstream accuracy-loss
guarantee (`docs/architecture.md`) -- the monitor deserves the same honesty, not a
weaker standard just because it's newer. Concretely, not yet checked:

- **Other target alphas.** A much smaller or larger alpha changes both how close
  in-control traffic naturally sits to the flagging floor and how much room `err_t`
  has to swing before `alpha_t` moves meaningfully -- `gamma`/`drift_margin` chosen
  well at alpha=0.80 are not guaranteed to have the same false-flag margin at, say,
  alpha=0.05 or alpha=0.95 without re-checking.
- **Other shift shapes.** This replay is a single abrupt regime change
  (`multifieldqa_en` throughout, then `hotpotqa` throughout) -- the easiest kind of
  shift to eventually detect, since every post-shift round carries the same signal.
  Gradual drift (a slowly worsening mix of the two distributions) or an intermittent/
  bursty shift would very plausibly need different `gamma`/`drift_margin` values to
  catch reliably without false-flagging, and this has not been tried.

Treat these defaults as a validated starting point for this project's own
calibration regime, not a general-purpose setting proven safe across alphas or shift
shapes.
