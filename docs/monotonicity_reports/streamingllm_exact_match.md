# Monotonicity report: StreamingLLM backend, exact-match loss, LongBench `multifieldqa_en`

Per Sec. 4.3 step 3 / step 5 of the project brief (and Phase 2's own instruction to
repeat this per backend, not treat it as a one-time Phase 1 formality): before
trusting CRC's threshold search for a given backend/loss/task combination, empirically
confirm that loss is non-increasing as the eviction budget grows. This report is that
check for `StreamingLLMBackend`, run on real model output, using the identical setup
as `h2o_exact_match.md` and `snapkv_exact_match.md` so all three are directly
comparable.

## Setup

- **Model**: Qwen2.5-0.5B-Instruct, `attn_implementation="eager"`, float32, CPU/MPS
  (Apple M4 Pro).
- **Backend**: `StreamingLLMBackend` (`kvpress.StreamingLLMPress`), default
  `n_sink=4`; no window-size clamp is needed here the way SnapKV needed one, since
  `StreamingLLMPress.score()`'s only precondition is `k_len > n_sink` (4), which
  every prompt in this sample clears by a wide margin (see `backends/streamingllm.py`).
- **Loss**: `ExactMatchLoss` (ground-truth containment) -- unchanged from the H2O and
  SnapKV reports.
- **Task**: LongBench `multifieldqa_en`, the same 39 records (of 150) whose entire
  document fits within 4000 tokens, selected with the same seed (0) as the H2O and
  SnapKV reports -- i.e. this is the *same* 39 prompts, not a fresh sample, so any
  difference between this report and the other two is attributable to the backend,
  not to sampling variance.
- **Budget grid**: 32, 64, 128, 256, 512, 1024, 4096 tokens (identical to the H2O and
  SnapKV reports).
- **n = 39** calibration prompts.

## Result

| budget | mean empirical loss |
|---|---|
| 32   | 0.923 |
| 64   | 0.923 |
| 128  | 0.923 |
| 256  | 0.897 |
| 512  | 0.897 |
| 1024 | 0.795 |
| 4096 | 0.564 |

- **Population-level (mean-curve) check: PASSED.** No adjacent-budget pair shows an
  increase in mean loss; the curve is non-increasing (weakly, with two flat stretches
  -- see below) across the entire grid.
- **Per-prompt violation rate: 0.85%** (2 out of 234 individual
  prompt/adjacent-budget-pair transitions) -- the same rate as the H2O and SnapKV
  reports, and the same kind of small-magnitude, sampling-noise-level violation CRC's
  own discussion treats as expected and survivable. It does not affect the
  population-level curve.
- **Sanity check**: loss at budget=4096 is 0.564 -- identical to the H2O and SnapKV
  reports at the same budget, to the digit. This is expected, not a coincidence: at
  budget=4096, every document in this 39-prompt sample is shorter than the budget, so
  `compression_ratio=0.0` for all three backends, and `ScorerPress.compress()`
  short-circuits to a no-op (`if self.compression_ratio == 0: return keys, values`)
  identically regardless of which press is nominally in effect. All three backends
  must converge to the same baseline generation at zero eviction; this is a real
  cross-check that the three loss matrices were computed consistently, not an
  independent result.

## Reading the loss floor and the shape of the curve

The 0.564 floor at budget=4096 is Qwen2.5-0.5B-Instruct's own baseline inaccuracy on
this task (see the H2O report for the full discussion) -- identical here for the
reason above, and not something any backend's eviction quality can be judged against.

Where StreamingLLM differs from H2O and SnapKV is the *shape* of the curve, and this
difference is a real, expected property of the eviction strategy, not a bug:

| budget | H2O | SnapKV | StreamingLLM |
|---|---|---|---|
| 32   | 0.949 | 1.000 | 0.923 |
| 64   | 0.949 | 1.000 | 0.923 |
| 128  | 0.923 | 0.846 | 0.923 |
| 256  | 0.923 | 0.744 | 0.897 |
| 512  | 0.821 | 0.718 | 0.897 |
| 1024 | 0.769 | 0.667 | 0.795 |
| 4096 | 0.564 | 0.564 | 0.564 |

Two things stand out, both traceable directly to `StreamingLLMPress.score()`'s
mechanism (keep the first `n_sink=4` tokens plus a recency window, evict a contiguous
block in between, using no content-dependent scoring at all):

1. **StreamingLLM has the best loss of the three backends at the smallest budget**
   (0.923 at budget=32, vs. 0.949 for H2O and 1.000 for SnapKV). The question in this
   task's prompt template is appended *after* the document, so it always falls inside
   the recency window regardless of budget -- StreamingLLM never has to "decide" to
   keep the question the way a content-scored backend implicitly does, and at very
   small budgets that's enough to edge out the other two.
2. **StreamingLLM is flatter and plateaus** where H2O and SnapKV keep improving: loss
   is identical at 32 and 64, identical again at 256 and 512, and by budget=1024
   (0.795) it is worse than both H2O (0.769) and SnapKV (0.667) at the same budget --
   a real reversal of the mid-budget ranking seen in the SnapKV report. This is the
   direct consequence of evicting purely by *position* rather than by *content*:
   StreamingLLM cannot tell whether the block of tokens it drops (the middle of the
   document, right after the sink) contains the answer-bearing sentence, so
   additional budget only helps to the extent it shrinks that dropped block's
   *position range* -- it does nothing to preferentially rescue whichever tokens
   the model would actually attend to, the way H2O's observed-attention scoring or
   SnapKV's window-attention scoring do. On a single-document QA task where the
   answer can be anywhere in the document, this predicts exactly the flatter,
   plateaued, eventually-worse-at-moderate-budgets curve observed here.

This is not treated as a problem to explain away: it is StreamingLLM's designed
trade-off (cheap, content-independent, position-only eviction) showing up honestly in
a real measured curve, on a task shape (single document, answer position unknown)
where content-independence is expected to cost accuracy relative to content-scored
backends at the same budget. It does not threaten monotonicity, which only requires
the curve be non-increasing in budget for a fixed backend -- and it is.

## Conclusion

The monotonicity assumption holds for StreamingLLM/exact-match/`multifieldqa_en`/
Qwen2.5-0.5B-Instruct at the population level. Calibration on this combination is
trusted and can proceed to the repeat-split coverage-validation and cross-backend
comparison steps.

With this report, Phase 2 step 2 is complete: H2O, SnapKV, and StreamingLLM are all
validated (population-level monotonicity holds, ~0.85% per-prompt violation rate in
all three, consistent with sampling noise); PyramidKV is documented as excluded on
this hardware (`pyramidkv_exact_match.md`). Per the original phase-2 instructions,
step 3 (the metric-degradation loss) is held pending further direction.
