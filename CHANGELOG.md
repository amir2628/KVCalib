# Changelog

## 0.4.0 (Phase 4)

- `kvcalib.telemetry.otel_export`: OpenTelemetry export for calibration and
  deployment-time decisions. `export_calibration_span` emits a `kvcalib.calibrate`
  span (plus one `kvcalib.group_result` child span per group for
  `MondrianRiskControl` results); `export_generation_event` attaches a
  `kvcalib.generation` *event* to the caller's current span via `Span.add_event()`
  rather than creating a new span, since a single audit-log record is a
  point-in-time fact, not an operation being timed. Checked OTel's GenAI semantic
  conventions first -- nothing there covers eviction budgets or guarantees
  (`gen_ai.usage.cache_*` is provider-managed prompt caching, a different
  mechanism from KV-cache eviction) -- so this defines a project-specific
  `kvcalib.*` namespace instead. Both functions are opt-in and caller-driven, like
  `persistence.audit_log.append_audit_record`; neither changes `Calibrator`'s
  public API. New `otel` extra (API only; the host app supplies its own SDK).
- `kvcalib.monitor.streaming.StreamingCalibrator`: windowed recalibration
  triggered by the existing `ACIDriftMonitor`, over a fixed-size sliding window of
  freshly-labeled prompts. Not an online generalization of CRC itself -- that
  would need the full per-budget loss curve on every live request, i.e. paying
  full batch-calibration cost continuously instead of once. Four costs documented
  directly in the module: no measurement-cost optimization (full re-measurement
  every round, to avoid the correctness risk of silently splicing rows measured
  under a since-changed configuration), requires an ongoing source of
  freshly-labeled data, window size trades against the minimum-n floor the same
  way a small Mondrian group does, and the windowing policy is a heuristic FIFO,
  not Barber et al.'s weighted nonexchangeable machinery. `recalibrate_now()`
  rebuilds the drift monitor fresh from the calibrator's current `alpha`/loss
  bound every time, so a stale target can never silently persist across a
  recalibration.
- Score-threshold-based eviction knobs, considered and **scoped out, not
  deferred**: all four backends and `kvpress`'s shared `ScorerPress` base were
  checked directly, and the rank-based (top-N via `topk`) design used throughout
  means there is no score-cutoff quantity anywhere in the mechanism to expose --
  `n_kept` already *is* the token budget KVCalib already controls. Not a
  `kvpress`/KVCalib gap; confirmation the existing token-budget abstraction was
  already the right shape.
- Packaging polish: fixed a stale package version (`0.1.0` despite `CHANGELOG.md`
  already at 0.3.0) and incorrect `[project.urls]` (pointed at
  `github.com/kvcalib/kvcalib` instead of the actual repo); updated
  `docs/architecture.md`'s module layout, which had drifted since Phase 1 (missing
  Phase 2's backends/loss and Phase 2/4's `monitor`/`telemetry` packages
  entirely); replaced a hand-rolled example-only SnapKV backend in
  `examples/cross_backend_comparison.py` with the real library one, now that it's
  existed since Phase 2.
- `.github/workflows/publish.yml`: PyPI Trusted Publishing (OIDC), triggered by
  pushing a `v*.*.*` tag -- no API token stored or referenced anywhere. See
  `CONTRIBUTING.md`'s release-process section, including where a manual-approval
  gate now has to live (the `pypi` GitHub Environment's required-reviewers
  setting) given there's no separate "draft a Release" pause to hook into.

## 0.3.0 (Phase 3)

- `MondrianRiskControl` (`core/risk_control.py`): Mondrian-style group-conditional
  risk control, calibrating a separate budget per group (via
  `CalibrationPrompt.metadata`) instead of one pooled budget. Implemented as a
  second `RiskControlMethod` -- `Calibrator`'s public API is unchanged; `method`
  now also accepts a pre-built `RiskControlMethod` instance, the same way
  `backend`/`loss` already work. A group below `minimum_calibration_size` falls
  back to the pooled outcome rather than getting a fabricated per-group number
  (`GroupOutcome.fell_back_to_global`). See
  `docs/group_conditional_risk_control.md`.
- **Analysis/reporting only, by design**: `risk_controlled_cache()` still serves
  the single pooled `calibrated_budget` regardless of group; every per-group
  guarantee string (`render_group_guarantee`) says so explicitly and scopes its
  exchangeability claim to within-group traffic, not cross-group pooling.
  Per-group routing at serve time is deferred to a later phase.
- Group-conditional coverage validation
  (`docs/coverage_validation/group_conditional_coverage.md`): real repeat-split
  validation against the existing H2O + `multifieldqa_en` loss matrix, grouped by
  context-length bucket (short/long, split at the median -- the task has no
  subcategory field of its own; `hotpotqa` deliberately excluded as it's a
  shifted distribution for the exchangeability negative control, not a second
  group of one exchangeable population). Two real findings: at alpha=0.80 the
  pooled budget (1782 tokens) fits neither group -- short-context prompts need
  15% less, long-context prompts need 22% more; at alpha=0.05, `n_min=20`
  exceeds the entire 17-member "long" group before any split is drawn, a
  structural floor rather than unlucky sampling.

## 0.2.0 (Phase 2)

- `SnapKVBackend`, `StreamingLLMBackend`: thin pass-throughs to `kvpress.SnapKVPress`
  / `kvpress.StreamingLLMPress`, following the same pattern as `H2OBackend`. Both
  validated for monotonicity (real model output, same 39-prompt `multifieldqa_en`
  sample and budget grid as H2O) -- see `docs/monotonicity_reports/`.
- `PyramidKVBackend`: implemented (budget-to-ratio translation is correct) but
  documented as excluded from coverage validation and cross-backend comparison on
  non-CUDA hardware -- `transformers`' non-flash attention paths can't support its
  per-layer variable cache length outside `flash_attention_2`/`_3`, which are
  hard-gated to CUDA/HIP/Cambricon-MLU. See
  `docs/monotonicity_reports/pyramidkv_exact_match.md`.
- Cross-backend comparison (`docs/coverage_validation/cross_backend_comparison.md`):
  repeat-split coverage validation extended to all three runnable backends; at
  alpha=0.80, SnapKV achieves the smallest certified budget (median 256) vs. H2O
  (1024) and StreamingLLM (4096).
- `MetricDegradationLoss` (`losses/metric_degradation.py`): normalized relative
  token-F1 degradation vs. each prompt's own full-budget generation, meant to isolate
  eviction's effect from the model's own baseline-accuracy ceiling. Implemented and
  unit-tested, but its own monotonicity check against H2O **failed** on real data (a
  genuine population-level violation, not sampling noise) -- root-caused to raw
  token-F1 being diluted by free-form verbosity against this task's terse reference
  answers. **Parked, not used in Phase 2's coverage validation or cross-backend
  comparison.** See `docs/monotonicity_reports/h2o_metric_degradation.md`, including a
  flagged (not implemented) recall-only variant as a future direction.
- `ACIDriftMonitor` (`monitor/aci.py`, Gibbs & Candès arXiv:2106.00170): online
  tracker that raises typed `GuaranteeInvalidatedError` once live traffic drifts far
  enough from the calibration distribution that a fixed calibrated budget's
  guarantee no longer holds. Validated by replaying the real
  `multifieldqa_en` -> `hotpotqa` shift live-traffic-style: silent across 39
  in-control rounds, fires at round 28 of 60 on the shifted replay. Default
  `gamma`/`drift_margin` are empirically tuned against that one replay at one alpha,
  not a formal guarantee -- see the "Known limitations" note in
  `docs/negative_controls.md`.
- `pilot_task.compute_or_load_loss_matrix`'s cache now stores per-prompt generations
  independent of which loss scores them, so a new loss can be evaluated against
  already-cached real generations without re-running the model.

## 0.1.0 (Phase 1)

- `Calibrator`: Conformal Risk Control (`core/risk_control.py`) selects a cache budget
  with a finite-sample expected-accuracy-loss guarantee, for the H2O backend and an
  exact-match loss.
- Mandatory monotonicity check and minimum-calibration-size guard
  (`core/validation.py`), both refusing rather than silently producing a meaningless
  guarantee.
- `H2OBackend`: thin pass-through to `kvpress.ObservedAttentionPress`.
- `ExactMatchLoss`: ground-truth containment loss, bounded in [0, 1].
- `.save()`/`.load()` persistence and an append-only audit log.
- `risk_controlled_cache()`: a drop-in `kvpress`-compatible press at the calibrated
  budget.
- `kvcalib` CLI (`calibrate`, `check`).
- Real-model coverage-validation suite (repeat-split coverage table + two mandatory
  negative controls) against LongBench `multifieldqa_en`/`hotpotqa`.
