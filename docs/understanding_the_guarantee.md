# Understanding the guarantee

KVCalib returns a string like:

> Expected exact_match accuracy loss from evicting to budget=512 tokens is <= 0.05,
> assuming calibration and live traffic are exchangeable. Calibrated on n=340 prompts
> on 2026-07-22 using the h2o backend.

This page explains exactly what that sentence promises, what it depends on, and what
happens the moment that dependency stops holding.

## What "exchangeable" means, informally

Calibration measures the loss of your chosen eviction backend, at a grid of budgets,
on a batch of prompts you provide. The guarantee -- expected loss at the selected
budget is at most `alpha` -- is a mathematical consequence of one assumption:
**the live prompts your deployment actually serves look like a random draw from the
same population your calibration prompts were drawn from.** Formally, this is
exchangeability of the calibration losses and the loss on any future live prompt: no
future prompt should be systematically different in a way that changes its loss
distribution relative to the calibration batch.

This is a weaker assumption than "live traffic is i.i.d. with a known distribution"
-- you never need to name or model that distribution -- but it is not free. It fails
whenever the population itself changes: a new task type appears in production that
wasn't in your calibration set, documents get systematically longer, users start
asking harder questions, or you swap in a different model or prompt template.

## What happens when it's violated

Nothing in KVCalib's Phase 1 API detects a violation of exchangeability at serve time
-- that is what Phase 2's drift monitor (`monitor/aci.py`, an ACI-based online
tracker) is for. In Phase 1, the guarantee **silently stops applying**: the number
`alpha` is still printed, still true of the calibration population, but no longer
true of what you're actually serving. This is the single largest misuse risk of the
whole project. Two concrete failure patterns to watch for:

- **Distribution shift**: calibrate on short single-hop QA, deploy on long-document
  summarization -- the calibrated budget can produce measurably more than `alpha`
  loss on the new task. `tests/coverage_validation/test_negative_controls.py`
  demonstrates this deliberately, on real model runs, so this isn't a theoretical
  concern -- see the README's coverage-validation table.
- **Silent recalibration debt**: nothing forces you to recalibrate when your model,
  prompt template, or traffic mix changes. The fix is always the same and it is
  cheap: call `.recalibrate()` on a fresh, representative prompt batch. There is
  deliberately no other supported remedy -- not "adjust the backend," not "tune the
  scoring heuristic" -- because those don't address the actual failure (the
  calibration population no longer matching the live one).

## What the guarantee does *not* say

- It does not bound loss on **any single prompt** -- only the *expectation* over the
  same population the calibration set represents. A guarantee of `alpha <= 0.05`
  is compatible with occasional prompts losing much more than 5%, as long as the
  average across the population stays at or below 5%.
- It does not certify the eviction backend's own scoring quality. See the next
  section.
- It does not persist across a model upgrade, a prompt template change, or a new
  task type without recalibration -- see above.
- It is not a group-conditional (per task-type, per context-length bucket)
  guarantee in Phase 1/2 -- only the overall (marginal) population average is
  controlled. A single global budget is therefore necessarily conservative for
  whichever query type in your calibration set is hardest; Phase 3's
  `MondrianRiskControl` addresses this at the cost of needing more calibration
  data per group -- see `docs/group_conditional_risk_control.md`. Note that even
  with that extension, `risk_controlled_cache()` still serves a single pooled
  budget; the per-group numbers are analysis/reporting only as of Phase 3.

## KVCalib's guarantee vs. H2O's own guarantee

This distinction is worth stating plainly because the two are easy to conflate:

| | H2O's own guarantee | KVCalib's guarantee |
|---|---|---|
| **What it bounds** | How well H2O's greedy algorithm approximates H2O's own cumulative-attention importance score | Expected task-accuracy loss (e.g. exact-match degradation) from evicting to a given budget |
| **Established by** | A submodular approximation-ratio proof about the greedy algorithm | Measurement on your calibration prompts, via Conformal Risk Control |
| **Depends on your workload?** | No -- it's a property of the algorithm | Yes -- calibrated on, and only valid for, a population your traffic must resemble |
| **Says anything about downstream accuracy?** | No | Yes, that is its entire purpose |

H2O's guarantee tells you its heuristic is a good approximation of *itself*. It says
nothing about whether tokens it decides to keep are the ones that matter for your
task, and nothing about what happens when your traffic isn't like whatever H2O was
tuned or evaluated against. KVCalib does not replace or improve H2O's scoring; it
answers a different question -- "given this scoring heuristic, used exactly as-is,
what budget keeps my task's accuracy loss under a number I chose, with a guarantee
that holds as long as my traffic keeps looking like what I calibrated on."
