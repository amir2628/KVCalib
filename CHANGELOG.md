# Changelog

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
