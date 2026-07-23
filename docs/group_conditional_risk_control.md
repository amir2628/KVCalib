# Group-conditional risk control (Phase 3)

`MondrianRiskControl` (`kvcalib.core.risk_control`) calibrates a separate budget per
query group -- task category, context-length bucket, or any other key present in
`CalibrationPrompt.metadata` -- instead of one budget calibrated against the pooled
population. This page explains what it buys, what it costs, and, most importantly,
what it does *not* yet do. See
[`docs/coverage_validation/group_conditional_coverage.md`](coverage_validation/group_conditional_coverage.md)
for both sides of that argument validated on real data, not just the theory below.

## Scope: analysis/reporting only, not yet a deployment change

**`Calibrator.risk_controlled_cache()` is unchanged by this feature.** It still
returns a single `RiskControlledCache` press configured at the pooled
`calibrated_budget`, and serves every live request with that one budget regardless
of which group the request would fall into. There is no group-assignment step in
the serving path (`RiskControlledCache.compress()`) that reads a live prompt's
metadata and routes it to its own group's budget.

What group-conditional calibration gives you today is a `CalibrationResult` whose
`group_results` field reports, per group, the tighter budget that *could* be
certified for that group specifically -- useful for analysis ("how much more could
we compress if we served summarization and QA traffic differently?"), and for
`docs/coverage_validation` reporting. Every per-group guarantee string
(`render_group_guarantee`) says this in the sentence itself, so a group's own
guarantee text can't be misread as describing what gets served right now.

Wiring per-group budgets into the actual serving path is future work -- a
candidate for Phase 4 -- and requires solving a separate problem: classifying a
*live* incoming prompt into its group at request time (e.g. from request metadata
supplied by the caller, or a task classifier), which this phase does not attempt.

## Why group-conditional guarantees aren't free

Both CRC and split-conformal guarantees come from a finite-sample rank/quantile
argument over the calibration sample: with `n` exchangeable calibration points, the
achievable coverage level is quantized in steps of `1/n`, and `n` must clear the
`minimum_calibration_size(alpha, bound)` floor for the correction term to leave any
room below `alpha` at all (see `docs/understanding_the_guarantee.md` and
`core/validation.py`). A Mondrian-style group-conditional guarantee
(Vovk, Gammerman & Shafer, *Algorithmic Learning in a Random World*, 2005) applies
this same argument *separately within each group* -- which means each group needs
its own exchangeable calibration sample large enough to clear that floor on its
own. Stratifying by task type or context length doesn't create new calibration
data; it partitions the existing `n` across groups, so smaller groups are exactly
where this cost is paid.

## What happens when a group is too small

`MondrianRiskControl` checks each group's own `n_group` against
`minimum_calibration_size(alpha, bound)` before running CRC on that group in
isolation. A group that clears the floor gets its own CRC application over just
its own calibration prompts (`GroupOutcome.fell_back_to_global=False`). A group
below the floor does not get a fabricated or degenerate per-group number --
`GroupOutcome.fell_back_to_global=True` marks that it inherits the pooled/global
outcome (computed over every group's calibration prompts combined) instead. That
fallback value is a real, valid guarantee, but it is the marginal one, not a
guarantee specific to that group -- the same distinction Phase 1/2 already draw for
the pooled-only case (see "What the guarantee does *not* say" in
`docs/understanding_the_guarantee.md`).

## Using it

```python
from kvcalib import Calibrator
from kvcalib.core.risk_control import MondrianRiskControl

calibrator = Calibrator(
    alpha=0.1,
    backend=backend,
    method=MondrianRiskControl(group_by="task_category"),
)
result = calibrator.fit(calibration_set, model, budget_grid=[128, 256, 512, 1024])

result.calibrated_budget          # pooled budget -- what risk_controlled_cache() serves
result.group_results["qa"].calibrated_budget  # what COULD be certified for "qa" specifically
```

Every `CalibrationPrompt` in `calibration_set` must carry `metadata["task_category"]`
(or whatever key is passed as `group_by`); a prompt missing the key raises
`ValueError` rather than being silently grouped with others under a `None` bucket.
