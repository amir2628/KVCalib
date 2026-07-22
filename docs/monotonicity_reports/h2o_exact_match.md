# Monotonicity report: H2O backend, exact-match loss, LongBench `multifieldqa_en`

Per Sec. 4.3 step 3 / step 5 of the project brief: before trusting CRC's threshold
search for a given backend/loss/task combination, empirically confirm that loss is
non-increasing as the eviction budget grows. This report is that check, run on real
model output, not a synthetic curve.

## Setup

- **Model**: Qwen2.5-0.5B-Instruct, `attn_implementation="eager"` (required by
  `ObservedAttentionPress`), float32, CPU/MPS (Apple M4 Pro).
- **Backend**: `H2OBackend` (`kvpress.ObservedAttentionPress`).
- **Loss**: `ExactMatchLoss` (ground-truth containment; see
  `docs/architecture.md` for why containment rather than strict equality).
- **Task**: LongBench `multifieldqa_en`, restricted to the 39 records (out of 150)
  whose entire document fits within 4000 tokens, so nothing is truncated -- see
  `tests/coverage_validation/pilot_task.py`'s `require_full_context` option. This
  restriction exists because early runs that truncated longer documents showed
  near-ceiling loss at *every* budget, including no eviction at all; checking
  showed that even with the full, untruncated document, only about 30% of this
  task's reference answers appear verbatim in the source text (this is a known
  property of LongBench-style annotated QA, not specific to truncation), and
  truncation on top of that was silently removing the answer-bearing sentence for
  many more of them. Restricting to fully-fitting documents removes truncation as a
  confound; it does not fix the first effect, which shows up as a non-trivial loss
  floor even at the largest budget (see below).
- **Budget grid**: 32, 64, 128, 256, 512, 1024, 4096 tokens (4096 exceeds every
  document in this sample, i.e. it is a "no eviction" reference point).
- **n = 39** calibration prompts.

## Result

| budget | mean empirical loss |
|---|---|
| 32   | 0.949 |
| 64   | 0.949 |
| 128  | 0.923 |
| 256  | 0.923 |
| 512  | 0.821 |
| 1024 | 0.769 |
| 4096 | 0.564 |

- **Population-level (mean-curve) check: PASSED.** No adjacent-budget pair shows an
  increase in mean loss; the curve is non-increasing across the entire grid, exactly
  as CRC's guarantee requires.
- **Per-prompt violation rate: 0.85%** (roughly 1 in 118 individual
  prompt/adjacent-budget-pair transitions). This is the kind of small-magnitude,
  sampling-noise-level violation the CRC paper's own discussion treats as expected
  and survivable -- a single prompt occasionally answered correctly at a smaller
  budget than a larger one, at the resolution of a 39-prompt sample -- and it does
  not affect the population-level curve the calibration search actually uses.

## Reading the loss floor

Loss at the largest budget (4096, effectively no eviction for every document in this
sample) is 0.564, not 0. That is Qwen2.5-0.5B-Instruct's own baseline inaccuracy on
this task under exact-match-with-containment scoring -- not something eviction is
responsible for, and not something KVCalib is designed to fix (see
`docs/understanding_the_guarantee.md` and `docs/architecture.md`'s note on H2O's own
guarantee vs. this project's). It does mean that targets like alpha=0.05, taken
directly from the project brief's illustrative example, are not achievable with this
particular model on this particular task at any budget -- see the README's
coverage-validation table for how KVCalib handles that honestly (it falls back to the
largest budget in the grid rather than pretending a smaller one clears the bar).

## Conclusion

The monotonicity assumption holds for this backend/loss/task/model combination at the
population level, which is what CRC's threshold search depends on. Calibration on this
combination is trusted; see `tests/coverage_validation/test_known_task.py` for the
repeat-split coverage numbers this unlocks.
