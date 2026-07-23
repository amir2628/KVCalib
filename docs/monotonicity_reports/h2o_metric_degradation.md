# Monotonicity report: `MetricDegradationLoss` (token-F1), H2O backend, LongBench `multifieldqa_en`

**Status: FAILED.** Unlike the H2O/SnapKV/StreamingLLM exact-match reports, this is not
a pass. The population-level (mean) curve has a real, non-noise-level violation, and
the per-prompt violation rate is over 13x the rate all three backends showed under
`ExactMatchLoss`. Per the Phase 2 instruction, this is reported as-is rather than
adjusted, forced to pass, or quietly dropped -- see "Root cause" below for what's
actually driving it, confirmed by reading real generations, and "Conclusion" for what
is and isn't decided here.

## Setup

- **Model**: Qwen2.5-0.5B-Instruct, `attn_implementation="eager"`, float32, CPU/MPS
  (Apple M4 Pro).
- **Backend**: `H2OBackend` (`kvpress.ObservedAttentionPress`) -- the backend already
  trusted from Phase 1, per instruction, so any monotonicity failure here is
  attributable to the *loss*, not to an unvalidated backend.
- **Loss**: `MetricDegradationLoss` (`src/kvcalib/losses/metric_degradation.py`),
  default metric `token_f1` (SQuAD-style token-overlap F1, reusing
  `exact_match.normalize_answer`). Per prompt, per budget:
  `loss = clip((full_score - budget_score) / full_score, 0, 1)`, where `full_score`
  and `budget_score` are `token_f1` against the reference answer, and `full_score` is
  computed once at this prompt's largest grid budget (4096, the same no-eviction
  reference point used as the cross-check in the exact-match reports) and reused as
  the baseline for every budget.
- **Task**: LongBench `multifieldqa_en`, the same 39 records, same seed (0), same
  budget grid (32/64/128/256/512/1024/4096) as every prior report.
- **Generations**: reused verbatim from
  `tests/coverage_validation/_cache/multifieldqa_en_h2o_n39_maxdoc4000_full_seed0.json`
  -- the exact same model outputs `h2o_exact_match.md` was computed from, not a fresh
  run. `compute_or_load_loss_matrix` and its cache were refactored
  (`tests/coverage_validation/pilot_task.py`) so the cache stores generations
  independent of which loss scores them, and a new `_score_records` helper applies
  whichever loss is requested to those cached generations. Before trusting this for a
  new loss, the refactor was cross-checked by re-running `ExactMatchLoss` through the
  new code path against this same cache file: it reproduced `h2o_exact_match.md`'s
  numbers (0.949, 0.949, 0.923, 0.923, 0.821, 0.769, 0.564) bit-for-bit. This means the
  divergence documented below is attributable entirely to the loss function, not to
  new bugs in the refactored harness or to sampling a different set of generations.
- **n = 39** calibration prompts.

## Result

| budget | mean empirical loss |
|---|---|
| 32   | 0.4824 |
| 64   | 0.4455 |
| 128  | 0.4761 |
| 256  | 0.3584 |
| 512  | 0.2751 |
| 1024 | 0.1893 |
| 4096 | 0.0000 |

- **Population-level (mean-curve) check: FAILED.** Mean loss *increases* from 0.4455
  at budget=64 to 0.4761 at budget=128 (+0.0306) -- more budget makes the population-
  level loss worse, exactly the pattern CRC's threshold search assumes cannot happen.
- **Per-prompt violation rate: 11.54%** (27 out of 234 individual
  prompt/adjacent-budget-pair transitions) -- roughly 13.6x the ~0.85% rate every
  prior report (H2O, SnapKV, StreamingLLM, all under `ExactMatchLoss`) showed, and well
  above the magnitude those reports' own discussion treated as expected sampling
  noise. Several individual transitions swing the full range of the loss's bound (0 to
  1.0 in a single budget step), not a fractional wobble.
- **4096 loss is 0.0 by construction**, not an independent cross-check the way it was
  in the exact-match reports: `full_score` is defined *as* this prompt's own score at
  budget=4096, so loss at 4096 is trivially 0 for every prompt regardless of backend.
  This is expected from the loss's own definition, not a result to read anything into.

## Root cause (confirmed by reading actual generations, not inferred)

Three representative prompts show exactly what's driving the 64->128 population
violation and the elevated per-prompt rate:

```
idx=1   reference: "BERT, RoBERTa, ELECTRA, GPT-2, and XLM-RoBERTa."
  budget=64  f1=0.118  "The models used for dialect identification were transformers and recurrent neura..."
  budget=128 f1=0.000  "The models used for dialect identification in this paper were English models for..."

idx=9   reference: "It is well described by the Gaussian theory."
  budget=64  f1=0.273  "The dynamical behavior of the anisotropic order parameter following a quench to ..."
  budget=128 f1=0.000  "The dynamical behavior of the anisotropic order parameter following a quench to ..."

idx=21  reference: "VC-10 Squadron."
  budget=1024 f1=0.000 "During the initial landings of Marines on Saipan during the initial landings of ..."
  budget=512  f1=0.143 "During the initial landings of Marines on Saipan, Goodwin commanded the Observat..."
```

The mechanism is the interaction of two things, neither of which is a bug:

1. **The reference answers in this task are short, terse spans** ("VC-10 Squadron.",
   "It is well described by the Gaussian theory."), but the model's free-form
   generation is always a longer sentence or paragraph -- this is the exact same
   behavior `exact_match.py`'s own docstring documents as the reason it uses
   containment instead of string equality ("a model generating free-form
   continuations... routinely wraps a correct answer in a complete sentence").
   Token-F1's precision term is diluted by every extra non-answer token in that
   sentence, so `budget_score` and `full_score` are both small in absolute terms for
   most prompts (median full-budget F1 across this sample is ~0.5, and 4 of the 39
   records score *exactly* 0 even at budget=4096 -- see below) and therefore highly
   sensitive to which specific non-answer words the model happens to choose, which
   can differ between two budgets purely due to paraphrasing (e.g. idx=1 answers "the
   following models were used: 1. L2L (Large Lang..." at budget=512 vs "...XLM-
   RoBERTa (fin..." at budget=1024 -- neither is more "correct" by containment, but
   they score very differently by token overlap).
2. **H2O's eviction is a discrete threshold over per-token attention scores.** A small
   increase in budget changes exactly which tokens cross that threshold and survive,
   which is not guaranteed to change the generated wording "smoothly" -- a
   containment check is coarse enough that this rarely flips its binary outcome
   (hence the ~0.85% per-prompt rate in the exact-match reports), but token-F1 is a
   much higher-resolution statistic that registers every such wording change as a
   score movement, and because that movement is divided by an often-small
   `full_score` denominator, small numerator swings get amplified into large
   normalized-loss swings -- exactly the 0-to-1.0 single-step jumps seen above.

Supporting counts: of the 39 records, **4 have `full_score == 0` exactly** (the model's
free-form paraphrase at budget=4096 has zero token overlap with the reference at all --
this project's own ceiling-not-eviction's-fault case, correctly floored to loss=0 at
every budget for those 4 by the loss's definition), and the remaining 35 span
`full_score` from 0.105 to 1.0 with a median around 0.5 -- i.e. for a large share of
this sample, the normalization denominator itself is small enough that ordinary
generation-level noise (not a real accuracy trend) is what's visible in the resulting
loss curve.

This is not attributable to the harness refactor (verified above via the
`ExactMatchLoss` bit-for-bit cross-check on the same cache), not attributable to H2O
specifically (H2O is the one backend already trusted from Phase 1), and not a
different sample (identical 39 prompts, identical generations already used in
`h2o_exact_match.md`). It is a property of pairing raw token-F1 against short, terse
reference answers with a model that answers in free-form prose -- the same
verbosity-vs-terse-reference mismatch `ExactMatchLoss` was deliberately designed
around via containment, that this loss's raw-F1 definition does not similarly guard
against.

## Conclusion

`MetricDegradationLoss` (token-F1 variant) does **not** pass its monotonicity check on
H2O/`multifieldqa_en`/Qwen2.5-0.5B-Instruct: the population-level curve has a real
violation (not sampling noise by this project's own established bar), and the
per-prompt violation rate is over 13x what every other validated combination has
shown. This is not being forced to pass, adjusted, or quietly dropped. `ExactMatchLoss`
is unaffected by this finding and remains trusted for H2O, SnapKV, and StreamingLLM per
the earlier reports.

Holding for direction before doing anything further with this loss, per instruction --
in particular, not unilaterally deciding among the directions this finding suggests
(e.g. trying the ROUGE-L variant the project brief also named, which scores by longest
common subsequence rather than raw token overlap and may be less sensitive to
paraphrasing/reordering noise; revisiting whether a normalized-relative-degradation
loss needs a length- or verbosity-tolerant base metric to be viable against this kind
of terse-reference task at all; or holding metric-degradation entirely for Phase 2 and
proceeding to step 4 on `ExactMatchLoss` alone). Not pairing this loss with SnapKV or
StreamingLLM, and not proceeding to step 4, until directed.

**Update (direction received):** parked for Phase 2 -- not swapping in ROUGE-L as a
quick substitute, since it has the same structural shape (a precision-like term
diluted by verbosity, normalized by a small per-prompt denominator) and would likely
just reproduce this failure under a different name rather than address its cause.
Phase 2 step 4 proceeds on `ExactMatchLoss` alone, across H2O/SnapKV/StreamingLLM.

Flagged as a promising direction for a *future* pass, not something to implement now:
a **recall-only** variant -- score by what fraction of the reference's tokens appear
in the generation, dropping the precision term entirely -- would extend
`ExactMatchLoss`'s own containment-based tolerance for verbosity (verbosity is free;
only whether the correct content is present is scored) to a graded metric instead of
`ExactMatchLoss`'s binary one. That's a real design change (removing the term that's
diluted by verbosity, not swapping which overlap statistic computes it), which is why
it needs its own pass rather than a substitution inside this report.
