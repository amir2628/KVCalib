# Monotonicity report: SnapKV backend, exact-match loss, LongBench `multifieldqa_en`

Per Sec. 4.3 step 3 / step 5 of the project brief (and Phase 2's own instruction to
repeat this per backend, not treat it as a one-time Phase 1 formality): before
trusting CRC's threshold search for a given backend/loss/task combination, empirically
confirm that loss is non-increasing as the eviction budget grows. This report is that
check for `SnapKVBackend`, run on real model output, using the identical setup as
`h2o_exact_match.md` so the two are directly comparable.

## Setup

- **Model**: Qwen2.5-0.5B-Instruct, `attn_implementation="eager"`, float32, CPU/MPS
  (Apple M4 Pro). SnapKV's `score()` can fall back to computing its own window
  attention when eager attention weights aren't supplied, but eager was kept here
  for consistency with the H2O report and the rest of Phase 1.
- **Backend**: `SnapKVBackend` (`kvpress.SnapKVPress`), `window_size` clamped to
  `min(64, context_length // 2)` per prompt (see `backends/snapkv.py`).
- **Loss**: `ExactMatchLoss` (ground-truth containment) -- unchanged from the H2O
  report.
- **Task**: LongBench `multifieldqa_en`, the same 39 records (of 150) whose entire
  document fits within 4000 tokens, selected with the same seed (0) as the H2O
  report -- i.e. this is the *same* 39 prompts, not a fresh sample, so any
  difference between this report and H2O's is attributable to the backend, not to
  sampling variance.
- **Budget grid**: 32, 64, 128, 256, 512, 1024, 4096 tokens (identical to the H2O
  report).
- **n = 39** calibration prompts.

## Result

| budget | mean empirical loss |
|---|---|
| 32   | 1.000 |
| 64   | 1.000 |
| 128  | 0.846 |
| 256  | 0.744 |
| 512  | 0.718 |
| 1024 | 0.667 |
| 4096 | 0.564 |

- **Population-level (mean-curve) check: PASSED.** No adjacent-budget pair shows an
  increase in mean loss; the curve is non-increasing across the entire grid.
- **Per-prompt violation rate: 0.85%** (2 out of 234 individual
  prompt/adjacent-budget-pair transitions) -- the same rate as the H2O report, and
  the same kind of small-magnitude, sampling-noise-level violation CRC's own
  discussion treats as expected and survivable. It does not affect the
  population-level curve.
- **Sanity check**: loss at budget=4096 is 0.564 -- identical to H2O's report at the
  same budget, to the digit. This is expected, not a coincidence: at budget=4096,
  every document in this 39-prompt sample is shorter than the budget, so
  `compression_ratio=0.0` for both backends, and `ScorerPress.compress()`
  short-circuits to a no-op (`if self.compression_ratio == 0: return keys, values`)
  identically regardless of which press is nominally in effect. Both backends must
  converge to the same baseline generation at zero eviction; this is a real
  cross-check that the two loss matrices were computed consistently, not an
  independent result.

## Reading the loss floor and the shape of the curve

The 0.564 floor at budget=4096 is Qwen2.5-0.5B-Instruct's own baseline inaccuracy on
this task (see the H2O report for the full discussion) -- identical here for the
reason above, and not something either backend's eviction quality can be judged
against.

Where SnapKV differs from H2O is the *shape* of the curve at intermediate budgets:
H2O's mean loss only drops to 0.821 by budget=512, while SnapKV reaches 0.718 at the
same budget -- SnapKV is doing a visibly better job of retaining task-relevant tokens
at this budget on this task/model, within a single real, measured comparison (not yet
the repeat-split cross-backend result Phase 2 step 4 asks for, which will use held-out
splits rather than this full-sample curve).

## Conclusion

The monotonicity assumption holds for SnapKV/exact-match/`multifieldqa_en`/
Qwen2.5-0.5B-Instruct at the population level. Calibration on this combination is
trusted and can proceed to the repeat-split coverage-validation and cross-backend
comparison steps.
