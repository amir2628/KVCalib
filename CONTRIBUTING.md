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

## Release process

Publishing to PyPI is triggered by pushing a version tag, not a manual `twine
upload` -- `.github/workflows/publish.yml` runs on `push: tags: v*.*.*` and
authenticates via PyPI Trusted Publishing (OIDC), so there is no API token stored or
used anywhere in this repository. To cut a release:

1. Bump the version in **both** `pyproject.toml` (`[project].version`) and
   `src/kvcalib/__init__.py` (`__version__`) -- these must match; nothing checks
   this automatically.
2. Add a new section to `CHANGELOG.md` for the release, following the existing
   `0.X.0 (Phase N)` entries.
3. Commit, then tag and push the tag: `git tag v0.4.0 && git push origin v0.4.0`.

Pushing the tag is what triggers `publish.yml` directly -- it builds the sdist/wheel
and uploads them to PyPI with no separate manual publish step, and (unlike a
GitHub-Release-based trigger) no pause to draft or review anything before that
push. If a manual-approval safety net before an actual upload is wanted, it has to
come from the `pypi` GitHub Environment's own protection rules (Settings ->
Environments -> `pypi` -> required reviewers), not from the workflow trigger --
that's a repo-settings change, not something this file configures.
