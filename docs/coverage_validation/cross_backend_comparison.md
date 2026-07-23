# Phase 2 step 4: repeat-split coverage validation (SnapKV, StreamingLLM) and cross-backend comparison

Per Sec. 4.3 step 4 / the project brief's cross-backend comparison: at a fixed target
`alpha`, which backend achieves the smallest certified budget while satisfying CRC's
guarantee? This report extends `test_known_task.py`'s repeat-split coverage
validation (established for H2O, and reproduced in the README) to SnapKV and
StreamingLLM, then builds the comparison table itself. `ExactMatchLoss` only --
`MetricDegradationLoss` is parked pending further design work (see
`docs/monotonicity_reports/h2o_metric_degradation.md`); PyramidKV is excluded (see
`docs/monotonicity_reports/pyramidkv_exact_match.md`).

## Setup

- **Model**: Qwen2.5-0.5B-Instruct, `attn_implementation="eager"`, float32, CPU/MPS
  (Apple M4 Pro).
- **Backends**: `H2OBackend`, `SnapKVBackend`, `StreamingLLMBackend` -- the three
  already validated for monotonicity under `ExactMatchLoss`
  (`docs/monotonicity_reports/{h2o,snapkv,streamingllm}_exact_match.md`).
- **Loss**: `ExactMatchLoss`.
- **Task**: LongBench `multifieldqa_en`, the same 39 full-context records, same seed
  (0), same budget grid (32/64/128/256/512/1024/4096) as every prior report in this
  project.
- **Generations**: read from each backend's existing cache
  (`tests/coverage_validation/_cache/multifieldqa_en_{backend}_n39_maxdoc4000_full_seed0.json`)
  -- the same real model outputs the exact-match monotonicity reports were computed
  from. No new generation was run for this step.
- **Repeat-split protocol**: identical to `test_known_task.py`'s H2O table -- 70/30
  calibration/held-out split of the 39 prompts (n_calib=27, n_test=12), 200
  repeat-splits per alpha, `alpha in {0.01, 0.05, 0.10, 0.20, 0.60, 0.80}`. Each split
  resamples which of the 39 prompts play calibration vs. held-out test from the one
  real, fixed loss matrix; the expensive part (real generation under real eviction)
  happens once per backend, only the split assignment is resampled.
- **Cross-check**: running this harness's H2O row reproduces `test_known_task.py`'s
  already-published H2O numbers exactly (0.556 mean held-out loss with 100% fallback
  to budget=4096 at alpha=0.05/0.10/0.20; 0.556 at alpha=0.60 with 45% fallback;
  0.722 at alpha=0.80 with budgets in {512, 1024, 4096} and 0% fallback) -- confirming
  the shared `repeat_split_outcomes` helper this report and `test_known_task.py` both
  now call reproduces the trusted H2O result before being trusted for the two new
  backends.

## Per-backend repeat-split coverage tables

### H2O (reference, matches the published README table)

| alpha target | result | mean realized loss | fraction fell back to max budget | n_calib | n_test |
|---|---|---|---|---|---|
| 0.01 | refused -- `InsufficientCalibrationDataError` (n_calib=27 < required 100) | -- | -- | 27 | 12 |
| 0.05 | falls back to 4096 in all 200 splits | 0.556 | 100% | 27 | 12 |
| 0.10 | falls back to 4096 in all 200 splits | 0.556 | 100% | 27 | 12 |
| 0.20 | falls back to 4096 in all 200 splits | 0.556 | 100% | 27 | 12 |
| 0.60 | mixed: 4096 in 45% of splits, smaller budgets in the rest | 0.556 | 45% | 27 | 12 |
| 0.80 | genuine non-fallback selection: 512, 1024, or 4096 depending on the split | 0.722 | 0% | 27 | 12 |

### SnapKV

| alpha target | result | mean realized loss | fraction fell back to max budget | n_calib | n_test |
|---|---|---|---|---|---|
| 0.01 | refused -- `InsufficientCalibrationDataError` (n_calib=27 < required 100) | -- | -- | 27 | 12 |
| 0.05 | falls back to 4096 in all 200 splits | 0.556 | 100% | 27 | 12 |
| 0.10 | falls back to 4096 in all 200 splits | 0.556 | 100% | 27 | 12 |
| 0.20 | falls back to 4096 in all 200 splits | 0.556 | 100% | 27 | 12 |
| 0.60 | mixed: 4096 in 45% of splits, 1024 in the rest | 0.562 | 45% | 27 | 12 |
| 0.80 | genuine non-fallback selection: 128, 256, 512, 1024, or 4096 depending on the split | 0.743 | 1% | 27 | 12 |

### StreamingLLM

| alpha target | result | mean realized loss | fraction fell back to max budget | n_calib | n_test |
|---|---|---|---|---|---|
| 0.01 | refused -- `InsufficientCalibrationDataError` (n_calib=27 < required 100) | -- | -- | 27 | 12 |
| 0.05 | falls back to 4096 in all 200 splits | 0.556 | 100% | 27 | 12 |
| 0.10 | falls back to 4096 in all 200 splits | 0.556 | 100% | 27 | 12 |
| 0.20 | falls back to 4096 in all 200 splits | 0.556 | 100% | 27 | 12 |
| 0.60 | falls back to 4096 in all 200 splits | 0.556 | 100% | 27 | 12 |
| 0.80 | mixed: 4096 in 51.5% of splits, 1024 in the rest | 0.684 | 51.5% | 27 | 12 |

`alpha in {0.05, 0.10, 0.20}` fall back to the largest grid budget for **all three**
backends, identically -- this is the model's own ~0.556 baseline exact-match floor on
this task (see `docs/monotonicity_reports/h2o_exact_match.md`), not a backend-specific
weakness, and it caps every backend the same way regardless of eviction quality.
`alpha=0.60` starts to differentiate backends (H2O and SnapKV both clear it with a
non-trivial fraction of splits selecting a smaller budget; StreamingLLM still falls
back 100% of the time), and `alpha=0.80` is the target that was already known (from
the H2O README table) to select genuine, non-fallback budgets, so it's the one used
for the comparison below.

## Cross-backend comparison at alpha=0.80

| rank | backend | median selected budget | mean selected budget | distinct budgets selected | fraction at max budget (4096) | mean realized loss |
|---|---|---|---|---|---|---|
| 1 | **SnapKV** | **256** | **349** | {128, 256, 512, 1024, 4096} | 1% | 0.743 |
| 2 | H2O | 1024 | 1782 | {512, 1024, 4096} | 28% | 0.722 |
| 3 | StreamingLLM | 4096 | 2606 | {1024, 4096} | 51.5% | 0.684 |

**SnapKV achieves the smallest certified budget at alpha=0.80**, by a wide margin: a
median of 256 tokens vs. H2O's 1024 and StreamingLLM's 4096 (i.e. StreamingLLM's
median outcome, at this alpha, is "no real compression at all"). This ranking is the
real, repeat-split-validated version of what the single-full-sample curves already
showed in the monotonicity reports -- SnapKV's mean loss at moderate budgets
(0.718 at budget=512) was already visibly better than H2O's (0.821) and
StreamingLLM's (0.897) on the same 39 prompts -- and it is the direct, expected
consequence of SnapKV's content-scored eviction (keeps the tokens attended to by a
recent observation window) doing a better job of retaining task-relevant tokens on
this single-document QA task than either H2O's cumulative-attention scoring or
StreamingLLM's purely positional sink+recency scheme, which
`docs/monotonicity_reports/streamingllm_exact_match.md` already predicted would cost
accuracy specifically on tasks where the answer's position in the document is
unknown.

Two things worth being explicit about, since both are legitimate outcomes to report
plainly rather than smooth over:

- **"Smallest certified budget" is a distribution across repeat-splits, not a single
  number.** Because only 27 of the 39 prompts are calibration data in any given
  split, which specific budget clears the alpha=0.80 bar shifts from split to split
  (SnapKV alone selects five different budgets across the 200 splits, from 128 up to
  4096). The median and mean above summarize that distribution; `distinct_selected_budgets`
  in the underlying JSON (`tests/coverage_validation/_cache/cross_backend_report.json`)
  has the full set for anyone who wants the raw spread rather than a summary
  statistic.
- **StreamingLLM's ranking here is a fair, expected consequence of its own eviction
  strategy on this task, not an artifact.** Its position-only, content-independent
  eviction was already flagged in its own monotonicity report as likely to cost
  accuracy on a task where the answer can be anywhere in the document; falling back
  to (near-)max budget in the majority of alpha=0.80 splits is that prediction
  showing up in the real repeat-split numbers, not a new problem with the backend or
  this comparison's methodology.

## Conclusion

Repeat-split coverage validation now covers all three backends this project can run
end-to-end on this hardware (H2O, SnapKV, StreamingLLM), on `ExactMatchLoss`, with
results consistent both internally (H2O's numbers here reproduce the already-
published README table exactly) and against the single-full-sample curves the
monotonicity reports already showed. The cross-backend comparison at alpha=0.80
gives a real answer, from real repeat-split numbers rather than a single curve: SnapKV
achieves the smallest certified budget on this model/task, H2O second, StreamingLLM
third. Per Phase 2 step 4's scope, this used `ExactMatchLoss` only; `MetricDegradationLoss`
remains parked. Holding before step 5 (the ACI drift monitor) as instructed.
