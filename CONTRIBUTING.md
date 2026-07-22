# Contributing

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[kvpress,dev]"
```

## Test tiers

```bash
pytest tests/unit tests/property        # fast, no GPU, run on every commit
pytest tests/coverage_validation -m gpu  # requires a real model + kvpress; slow
pytest tests/integration                 # CLI end-to-end
```

Coverage-validation numbers (used in the README) are cached under
`tests/coverage_validation/_cache/`; regenerate with
`python scripts/compute_pilot_loss_matrix.py` after changing the pilot model, task
sample, or budget grid.

## Ground rules

- No eviction logic lives in this repository -- `backends/` are thin pass-throughs to
  `kvpress` press objects. If a change requires reimplementing scoring or eviction,
  it belongs in `kvpress`, not here.
- Every guarantee string returned to a caller must carry the exchangeability caveat
  (`core/validation.exchangeability_caveat`) -- never return a bare budget number.
- The monotonicity check and minimum-calibration-size guard
  (`core/validation.py`) must run before any new `RiskControlMethod` or loss is
  trusted; a new loss function needs a monotonicity report in
  `docs/monotonicity_reports/` before it's used in `tests/coverage_validation`.
- Coverage-validation numbers are real, measured results, not illustrative ones. If a
  number changes, rerun the suite and update the README rather than hand-editing the
  table.
