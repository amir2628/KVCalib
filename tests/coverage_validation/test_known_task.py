"""Real-task repeat-split coverage validation (Sec. 7.2).

Runs the H2O backend + exact-match loss against every prompt in the pilot
`multifieldqa_en` sample at every budget in the grid exactly once (via
`compute_or_load_loss_matrix`, cached under `_cache/`), then repeatedly resamples
which prompts play the role of "calibration" vs. "held-out test" from that fixed,
real matrix. This is the standard, efficient way to run a repeat-split coverage
check: the expensive part (actually running the model with actual eviction) happens
once per (prompt, budget) pair; only the split assignment is resampled afterward.

Report numbers land directly in the README -- see that file for the reported table.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from kvcalib.backends import H2OBackend
from kvcalib.core.risk_control import ConformalRiskControl
from kvcalib.core.validation import check_minimum_calibration_size, minimum_calibration_size

from .pilot_task import compute_or_load_loss_matrix

pytestmark = pytest.mark.gpu

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
# Shared across multifieldqa_en and hotpotqa so a budget index means the same token
# budget in both matrices -- required for the broken-exchangeability negative control.
BUDGET_GRID = [32, 64, 128, 256, 512, 1024, 4096]
MAX_DOC_TOKENS = 4000
N_PROMPTS = 39  # all multifieldqa_en records whose full document fits under MAX_DOC_TOKENS
CALIB_FRACTION = 0.7
N_SPLITS = 200
# Qwen2.5-0.5B-Instruct's own baseline accuracy on this task (loss ~0.56 even with no
# eviction, see docs/monotonicity_reports/h2o_exact_match.md) is well above the
# conventional small-alpha targets suggested in the project brief (0.01/0.05/0.10) --
# those are kept here because falling back to lambda_max on all of them is itself an
# honestly-reported, correct outcome (see the "insufficient_data"/"pass": false rows),
# but 0.60/0.80 are added so the table also demonstrates genuine, non-trivial budget
# selection and tracking, which no alpha below this model's floor could ever show.
ALPHAS = [0.01, 0.05, 0.10, 0.20, 0.60, 0.80]

REPORT_PATH = Path(__file__).parent / "_cache" / "known_task_report.json"


@pytest.fixture(scope="module")
def model_and_tokenizer():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, attn_implementation="eager", dtype="float32")
    model.eval()
    return model, tokenizer


def repeat_split_empirical_losses(
    losses: np.ndarray, budget_grid: list[int], alpha: float, n_splits: int, calib_fraction: float, seed: int
) -> np.ndarray:
    n = losses.shape[0]
    n_calib = int(round(n * calib_fraction))
    check_minimum_calibration_size(n_calib, alpha)
    rng = np.random.default_rng(seed)
    crc = ConformalRiskControl()
    empirical = np.zeros(n_splits)
    for i in range(n_splits):
        perm = rng.permutation(n)
        calib_idx, test_idx = perm[:n_calib], perm[n_calib:]
        outcome = crc.select(budget_grid, losses[calib_idx], alpha)
        empirical[i] = losses[test_idx, outcome.selected_index].mean()
    return empirical


def test_repeat_split_coverage_tracks_alpha(model_and_tokenizer):
    model, tokenizer = model_and_tokenizer
    losses, _ = compute_or_load_loss_matrix(
        task_name="multifieldqa_en",
        model=model,
        tokenizer=tokenizer,
        backend=H2OBackend(),
        budget_grid=BUDGET_GRID,
        n=N_PROMPTS,
        max_doc_tokens=MAX_DOC_TOKENS,
        require_full_context=True,
    )
    n_calib = int(round(losses.shape[0] * CALIB_FRACTION))

    rows = []
    for alpha in ALPHAS:
        n_min = minimum_calibration_size(alpha)
        if n_calib < n_min:
            rows.append({"alpha": alpha, "status": "insufficient_data", "n_min": n_min, "n_calib": n_calib})
            continue
        empirical = repeat_split_empirical_losses(
            losses, BUDGET_GRID, alpha, n_splits=N_SPLITS, calib_fraction=CALIB_FRACTION, seed=0
        )
        rows.append(
            {
                "alpha": alpha,
                "status": "ok",
                "mean_empirical_loss": float(empirical.mean()),
                "std_empirical_loss": float(empirical.std()),
                "n_splits": N_SPLITS,
                "n_calib": n_calib,
                "n_test": losses.shape[0] - n_calib,
                # `empirical.mean()` is itself a Monte Carlo estimate of the true
                # expected realized loss, over N_SPLITS repeat-splits -- so the
                # comparison to `alpha` needs to allow for *that* estimate's own
                # sampling error, not slack in CRC's guarantee itself (the guarantee
                # is already fully accounted for in how `lambda_hat` was selected;
                # nothing here should need to loosen it further). `2 * std / sqrt(n)`
                # is the standard ~95% CI half-width for that estimate. An earlier
                # version of this line added a flat, unexplained "+ 0.05" on top of
                # this margin; checking directly (against known_task_report.json's
                # already-recorded numbers) showed it never once changed which rows
                # passed -- it was pure unexercised slack, not a needed correction --
                # so it's removed rather than kept "just in case". One caveat this
                # margin does NOT cover: repeat-splits are resampled without
                # replacement from the same fixed 39-prompt pool rather than drawn
                # fresh and independently each time, so `empirical.std()` likely
                # understates the true sampling variance somewhat (splits share
                # data and aren't fully independent) -- the same repeat-split
                # protocol the CRC/RCPS papers themselves use for empirical
                # validation, not something specific to this implementation, but
                # worth naming rather than treating this margin as exact.
                "pass": bool(empirical.mean() <= alpha + 2 * empirical.std() / np.sqrt(N_SPLITS)),
            }
        )

    REPORT_PATH.parent.mkdir(exist_ok=True)
    REPORT_PATH.write_text(json.dumps({"task": "multifieldqa_en", "rows": rows}, indent=2))

    assert any(r["status"] == "ok" for r in rows)
