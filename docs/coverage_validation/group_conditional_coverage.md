# Phase 3 step 4: real-task group-conditional (Mondrian) coverage validation

Per Sec. 3 of the project brief (group-wise risk control) and the reading in
`docs/group_conditional_risk_control.md`: does calibrating a separate budget per
group actually buy anything on real data, and what does it cost? This report
extends `test_known_task.py`'s repeat-split coverage validation (H2O,
`multifieldqa_en`, established and reproduced in the README) with
`MondrianRiskControl`, using the same real, measured loss matrix, so the pooled and
group-conditional results are directly comparable.

## Setup

- **Model**: Qwen2.5-0.5B-Instruct, `attn_implementation="eager"`, float32, CPU/MPS
  (Apple M4 Pro) -- same as every prior repeat-split report in this project.
- **Backend**: `H2OBackend`, the Phase 1 pilot backend.
- **Loss**: `ExactMatchLoss`.
- **Task**: LongBench `multifieldqa_en`, the same 39 full-context records, same seed
  (0), same budget grid (32/64/128/256/512/1024/4096) as `test_known_task.py`.
- **Generations**: read from the existing H2O cache
  (`tests/coverage_validation/_cache/multifieldqa_en_h2o_n39_maxdoc4000_full_seed0.json`).
  No new generation was run for this step.
- **Repeat-split protocol**: identical 70/30 calibration/held-out split
  (n_calib=27, n_test=12), 200 repeat-splits per alpha,
  `alpha in {0.01, 0.05, 0.10, 0.20, 0.60, 0.80}` -- same grid as every prior
  report. Each split resamples which of the 39 prompts play calibration vs.
  held-out test from the one real, fixed loss matrix; `MondrianRiskControl`
  computes the pooled outcome plus one outcome per group from the calibration
  half of each split, and each group's held-out loss is measured only on the
  held-out prompts that actually belong to that group.
- **Cross-check**: the pooled side of this harness (`repeat_split_outcomes`,
  called with the same seed/split parameters) reproduces `test_known_task.py`'s
  already-published H2O numbers exactly: 0.556 mean held-out loss with 100%
  fallback to budget=4096 at alpha=0.05/0.10/0.20, 0.556 at alpha=0.60 with 45%
  fallback, 0.722 at alpha=0.80 with 0% fallback and mean selected budget 1782.

## Grouping rationale

Grouped by **context-length bucket** ("short"/"long", split at the median context
length among the 39 records: 22 short, 17 long). multifieldqa_en carries no
task-subcategory field of its own -- `all_classes` is null in the source LongBench
data, which is only populated for classification-style tasks -- so context length
is the natural within-task grouping variable available here, and it is one of the
two examples the project brief itself names ("task category or context-length
bucket"). The cached loss-matrix records only carry `{"task", "id"}` metadata (raw
document text isn't kept in the cache), so grouping required re-fetching the
source LongBench `multifieldqa_en.jsonl` and joining by `_id` to recover each
record's real, untruncated context length -- valid specifically because this
sample was built with `require_full_context=True` (see `test_known_task.py`):
every record's full document already fit under `max_doc_tokens`, so context length
here is not a truncation artifact.

**hotpotqa is deliberately not used as a second "group."** In this project hotpotqa
exists specifically as a distribution deliberately shifted away from
multifieldqa_en, for the broken-exchangeability negative control
(`test_negative_controls.py`) -- it is not a second stratum of one otherwise-
exchangeable population, which is the precondition Mondrian conformal prediction
requires within each group. Treating `{multifieldqa_en, hotpotqa}` as "groups"
would test distribution shift, not group-conditional calibration, and would
misrepresent what the guarantee actually promises.

## Full repeat-split table

`n_min` is `minimum_calibration_size(alpha)`; "certified" splits ran the group's own
CRC in isolation (`fell_back_to_global=False`); "fell back" splits inherited the
pooled outcome because the group's own calibration count didn't clear `n_min` that
split. Pooled numbers are shown for direct comparison (`repeat_split_outcomes` on
the same matrix, same seed).

| alpha | n_min | pooled: mean budget / mean loss / fallback rate | long (n≈17 of 39): certified splits / mean budget / mean loss (certified) | short (n≈22 of 39): certified splits / mean budget / mean loss (certified) |
|---|---|---|---|---|
| 0.01 | 100 | refused (n_calib=27 < 100) | -- (moot, pooled floor not cleared) | -- (moot) |
| 0.05 | 20 | 4096 / 0.556 / 100% | 0/200 | 1/200 (4096 / 0.500) |
| 0.10 | 10 | 4096 / 0.556 / 100% | 183/200 (4096 / 0.571) | 200/200 (4096 / 0.535) |
| 0.20 | 5 | 4096 / 0.556 / 100% | 200/200 (4096 / 0.571) | 200/200 (4096 / 0.535) |
| 0.60 | 2 | 4096 / 0.556 / 45% | 200/200 (4096 / 0.571, pass) | 200/200 (4096 / 0.535, pass) |
| 0.80 | 2 | 1782 / 0.722 / 0% | 200/200 (**2171** / 0.705, pass) | 200/200 (**1508** / 0.742, pass) |

Full per-split numbers, including fallback-bucket statistics for every alpha, are
in `tests/coverage_validation/_cache/group_conditional_report.json`.

`alpha in {0.05, 0.10, 0.20}` land on the same wall the pooled table already
documented: Qwen2.5-0.5B-Instruct's own ~0.53-0.57 baseline exact-match accuracy on
this task -- even with no eviction -- exceeds these targets regardless of budget,
pooled or per-group; the `pass: false` rows above are that ceiling, not a defect in
group-conditional calibration. `alpha=0.60/0.80` clear it, and `0.80` is where the
two groups' certified budgets are genuinely non-trivial and different from each
other, which is the interesting result below.

## Discussion: what per-group calibration buys, and what it costs

**What it buys, in real numbers.** At alpha=0.80, the pooled calibration certifies
a single budget of **1782** tokens (mean across splits). Splitting by context
length shows that number is the wrong one for *either* group: short-context
prompts only need **1508** tokens to hit the same accuracy target -- **15% less**
than the pooled budget -- while long-context prompts need **2171** -- **22% more**.
Pooling doesn't average out to something safe for both; it under-serves the
group that actually needed more budget (long) while over-provisioning the group
that didn't need as much (short). This is the real version of the claim
`docs/understanding_the_guarantee.md` and the project brief both make abstractly
("a single global budget is necessarily conservative for the hardest query type in
the calibration set") -- here it is, with a specific dataset, a specific pair of
numbers, and a specific direction of error for each group.

**What it costs, in real numbers, not a hypothetical.** At alpha=0.05, `n_min=20`
-- and the "long" group has only 17 members *in the entire 39-record pool*, before
any calibration/test split is even applied. No matter how the 70/30 split falls,
"long"'s calibration subset (≈17 × 0.7 ≈ 12, confirmed by the report's
`mean_n_group_calib≈11.76`) can never reach 20. This is not unlucky sampling that a
different seed or a few more splits would fix -- it is a **structural**
impossibility at this split ratio and this alpha: the group is smaller than the
number the correction term requires, full stop. "short" (22 members, ≈15-16 in
calibration) is close enough to the floor that it clears it in all 200 of 200 splits
at alpha=0.10 but only 1 of 200 at alpha=0.05 -- illustrating that this cost isn't a
binary "grouping works" / "grouping doesn't work" but a hard, alpha-dependent
threshold that a 39-record dataset sits right on top of. Getting genuine
group-conditional guarantees at low alpha here would require substantially more
calibration data per group, not a smarter algorithm -- exactly the "not free" cost
argued in `docs/group_conditional_risk_control.md` from the theory side, now shown
on real data.

## Conclusion

`MondrianRiskControl`, validated on the same real H2O + `multifieldqa_en` matrix
used throughout this project, reproduces the pooled result exactly when used as a
cross-check, and at alpha=0.80 -- the one target with headroom above this pilot
model's own accuracy ceiling -- produces two real, different, non-trivial per-group
budgets (1508 for short-context prompts, 2171 for long-context prompts) against a
single pooled number (1782) that fits neither group well. At lower alphas, the same
real data shows the floor this method is built to respect: `n_min` for alpha=0.05
(20) exceeds the entire "long" group's population (17) before any split is even
drawn, so that group cannot support its own guarantee at that target no matter how
splits are resampled, and correctly falls back to the pooled (marginal) guarantee
rather than fabricating a number. As throughout this project, this validation used
`ExactMatchLoss` and the H2O backend only; extending it to `MetricDegradationLoss`
or other backends is not part of this phase's scope.

This remains analysis/reporting only, per `docs/group_conditional_risk_control.md`:
`Calibrator.risk_controlled_cache()` still serves the single pooled
`calibrated_budget` regardless of group. Nothing in this report changes what gets
served at deploy time.
