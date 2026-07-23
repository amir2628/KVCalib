# Architecture

## Module layout

```
core/
  types.py           CalibrationPrompt (input data model; .metadata used by group-conditional calibration)
  risk_control.py     RiskControlMethod interface + ConformalRiskControl (CRC) + MondrianRiskControl (Phase 3)
  validation.py        monotonicity check, minimum-n guard, exchangeability caveat
  result.py            CalibrationResult/GroupCalibrationResult (output data models) + guarantee-text rendering
  calibrator.py        Calibrator: ties the above together into .fit()/.recalibrate()/.save()/.load()
backends/
  base.py              Backend protocol
  h2o.py               H2OBackend: thin pass-through to kvpress.ObservedAttentionPress
  snapkv.py            SnapKVBackend: thin pass-through to kvpress.SnapKVPress (Phase 2)
  pyramidkv.py         PyramidKVBackend: thin pass-through to kvpress.PyramidKVPress (Phase 2; excluded from
                       coverage validation on non-CUDA hardware, see README)
  streamingllm.py      StreamingLLMBackend: thin pass-through to kvpress.StreamingLLMPress (Phase 2)
losses/
  exact_match.py       ExactMatchLoss: 1 - exact_match(generated, reference_answer)
  metric_degradation.py  MetricDegradationLoss: relative token-F1 degradation (Phase 2; parked, not validated
                       -- see README)
monitor/
  aci.py                ACIDriftMonitor: online drift detection via Adaptive Conformal Inference (Phase 2)
  streaming.py           StreamingCalibrator: windowed recalibration triggered by ACIDriftMonitor (Phase 4)
  exceptions.py          GuaranteeInvalidatedError
telemetry/
  otel_export.py         OpenTelemetry span/event export for calibration and generation decisions (Phase 4)
runtime/
  generation.py         generate_with_budget: run one (backend, budget, prompt) through kvpress
  risk_controlled_cache.py   RiskControlledCache: the deploy-time drop-in kvpress press
persistence/
  state_store.py        CalibrationResult <-> JSON, calibration-set hashing
  audit_log.py           append-only JSONL log of deployment-time generations
cli/
  main.py                `kvcalib calibrate`, `kvcalib check`
```

## Why `Backend.apply` takes `context_length`

The project brief's Backend sketch is `apply(self, model, budget)`. In practice,
`kvpress` presses are parameterized by `compression_ratio` (a fraction of the cache to
drop), not an absolute token count. Turning a fixed token *budget* into the right
ratio requires knowing how long the specific prompt's context is -- the same budget
corresponds to a different ratio for a 200-token prompt than for a 2000-token one.
`Backend.apply(model, budget, context_length)` reflects that necessity; it is a
consequence of `kvpress`'s actual control surface, not a reinterpretation of it.

## Why `RiskControlledCache` builds its underlying press lazily, per layer, per call

The same budget-vs-ratio issue means a single "calibrated press" can't be built once,
up front, the way a normal `kvpress` press is: different prompts at deploy time have
different context lengths, so the ratio has to be computed at the moment the context
length is actually known. `RiskControlledCache` (in `runtime/risk_controlled_cache.py`)
subclasses `kvpress.BasePress` and overrides only `compress()`: it reads the true
key-cache length off the tensor it's handed (`keys.shape[2]`), asks `Backend.apply`
for a press configured for exactly that length, and delegates the whole eviction
decision to that press's own `compress()`. No scoring or eviction logic is
implemented in this project at any point -- every ranking-and-drop decision happens
inside the wrapped `kvpress` press.

## Why `ExactMatchLoss` compares against `reference_answer`, not a full-cache run

The project brief's per-prompt loss sketch (Sec. 4.3) writes
`loss(B, x) = 1 - exact_match(y_evicted(B, x), y_full(x))`, using `y_full(x)` for the
comparison target. Two readings are possible: compare against the model's own
*unconstrained* (no-eviction) output, or against the prompt's ground-truth
`reference_answer`. This project takes the second reading, because:

- `CalibrationPrompt.reference_answer` is explicitly documented as "required for
  exact-match ... losses" -- the data model only supports this reading directly.
- "Accuracy loss" is naturally a statement about correctness against ground truth,
  not about self-consistency with an unconstrained run (a model that is
  confidently wrong with a full cache is not a case eviction should get credit for
  matching).

This is a flagged interpretation of an ambiguous notation in the brief, not a silent
deviation -- documented here rather than off in some other design doc.

`ExactMatchLoss` checks containment (normalized reference is a substring of the
normalized generation), not full-string equality. A model producing free-form
continuations routinely wraps a correct answer in a full sentence; requiring exact
equality would count that verbosity as an eviction-caused accuracy loss it isn't
measuring. This was discovered empirically while producing the coverage-validation
numbers in the README: strict equality against real LongBench references left almost
no separation between "no eviction" and "heavy eviction," because most of the loss
came from phrasing rather than content -- see the README's coverage-validation
section for the actual numbers this fixed.

## `Calibrator.fit()`'s tokenizer inference

The brief's usage sketch calls `calibrator.fit(calibration_set, model=my_model,
budget_grid=[...])` with no tokenizer. Since exact-match loss requires generating and
comparing text, a tokenizer is required somewhere. `fit(..., tokenizer=None)` accepts
an explicit tokenizer and, if omitted, attempts
`AutoTokenizer.from_pretrained(model.name_or_path)` as a convenience -- a minor,
flagged extension of the brief's simplified snippet, not a contract change.

## Why there's no `scipy` dependency

CRC's threshold selection (Sec. 4.3) is a mean plus a fixed correction term, not an
order statistic -- unlike RCPS-style quantile corrections, nothing here needs
`scipy`'s quantile/interpolation machinery. `numpy` alone is enough for
`core/risk_control.py`.

## Backend/loss registries

`backends.BACKEND_REGISTRY` and `losses.LOSS_REGISTRY` map the string names persisted
in `CalibrationResult` (`backend`, `loss_fn`) back to constructible classes, so
`Calibrator.load(path)` can work with just a path, matching the brief's example,
rather than requiring the caller to reconstruct and pass the backend/loss objects by
hand every time.

## Relationship to H2O's own guarantee

H2O (arXiv:2306.14048) proves a submodular approximation-ratio bound: its greedy
eviction algorithm provably approximates *its own* cumulative-attention importance
score well. That is a statement about how close H2O's greedy heuristic gets to the
best possible outcome under H2O's own scoring objective -- it says nothing about
whether that objective tracks downstream task accuracy, and nothing about what
happens under distribution shift between calibration and deployment. KVCalib's
guarantee is a distribution-free bound on expected *task-accuracy degradation*,
established by measurement (Conformal Risk Control) rather than by proof about the
scoring algorithm. The two guarantees are about different objects and do not
compose or substitute for one another; conflating them is the single most likely
source of misuse of this library, hence this section and
`docs/understanding_the_guarantee.md`.
