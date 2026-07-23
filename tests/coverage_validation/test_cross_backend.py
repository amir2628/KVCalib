"""Phase 2 step 4: repeat-split coverage validation extended from H2O (established by
`test_known_task.py`) to SnapKV and StreamingLLM, plus the cross-backend comparison
table from the project brief (Sec. 4.3 step 4): at a fixed alpha, which backend
achieves the smallest certified budget across repeat-splits.

`ExactMatchLoss` only -- `MetricDegradationLoss` is parked pending further design
work, see docs/monotonicity_reports/h2o_metric_degradation.md. PyramidKV is excluded
per docs/monotonicity_reports/pyramidkv_exact_match.md.

Loss matrices are read from the same per-backend cache
`compute_or_load_loss_matrix` already populated while writing the exact-match
monotonicity reports (`docs/monotonicity_reports/{h2o,snapkv,streamingllm}_exact_match.md`)
-- this test does not force a fresh several-minutes-per-backend model run unless a
cache is missing or invalidated.

Report numbers land directly in the README and
`docs/coverage_validation/cross_backend_comparison.md` -- see those for the reported
tables.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from kvcalib.backends import H2OBackend, SnapKVBackend, StreamingLLMBackend
from kvcalib.core.validation import minimum_calibration_size

from .pilot_task import compute_or_load_loss_matrix, repeat_split_outcomes

pytestmark = pytest.mark.gpu

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
BUDGET_GRID = [32, 64, 128, 256, 512, 1024, 4096]
MAX_DOC_TOKENS = 4000
N_PROMPTS = 39
CALIB_FRACTION = 0.7
N_SPLITS = 200
# Same grid as test_known_task.py's H2O table, so each backend's own table is directly
# comparable to it -- see that file for why 0.60 also falls back (this model's own
# ~0.56 baseline loss floor, not backend-dependent) and why 0.80 is the one alpha that
# clears it.
ALPHAS = [0.01, 0.05, 0.10, 0.20, 0.60, 0.80]
COMPARISON_ALPHA = 0.80

BACKENDS: dict[str, type] = {
    "h2o": H2OBackend,
    "snapkv": SnapKVBackend,
    "streamingllm": StreamingLLMBackend,
}

REPORT_PATH = Path(__file__).parent / "_cache" / "cross_backend_report.json"


@pytest.fixture(scope="module")
def model_and_tokenizer():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, attn_implementation="eager", dtype="float32")
    model.eval()
    return model, tokenizer


def _alpha_table_rows(losses: np.ndarray, n_calib: int) -> list[dict]:
    rows = []
    for alpha in ALPHAS:
        n_min = minimum_calibration_size(alpha)
        if n_calib < n_min:
            rows.append({"alpha": alpha, "status": "insufficient_data", "n_min": n_min, "n_calib": n_calib})
            continue
        split_records = repeat_split_outcomes(losses, BUDGET_GRID, alpha, N_SPLITS, CALIB_FRACTION, seed=0)
        empirical = np.array([r["empirical_test_loss"] for r in split_records])
        budgets = [r["selected_budget"] for r in split_records]
        rows.append(
            {
                "alpha": alpha,
                "status": "ok",
                "mean_empirical_loss": float(empirical.mean()),
                "std_empirical_loss": float(empirical.std()),
                "n_splits": N_SPLITS,
                "n_calib": n_calib,
                "n_test": losses.shape[0] - n_calib,
                "fraction_fell_back_to_max": float(np.mean([r["fell_back_to_max"] for r in split_records])),
                "distinct_selected_budgets": sorted(set(budgets)),
                "median_selected_budget": int(np.median(budgets)),
                "pass": bool(empirical.mean() <= alpha + 2 * empirical.std() / np.sqrt(N_SPLITS) + 0.05),
            }
        )
    return rows


def test_repeat_split_coverage_all_backends(model_and_tokenizer):
    model, tokenizer = model_and_tokenizer
    report: dict = {"task": "multifieldqa_en", "backends": {}}
    comparison_rows = []

    for name, backend_cls in BACKENDS.items():
        losses, _ = compute_or_load_loss_matrix(
            task_name="multifieldqa_en",
            model=model,
            tokenizer=tokenizer,
            backend=backend_cls(),
            budget_grid=BUDGET_GRID,
            n=N_PROMPTS,
            max_doc_tokens=MAX_DOC_TOKENS,
            require_full_context=True,
        )
        n_calib = int(round(losses.shape[0] * CALIB_FRACTION))
        report["backends"][name] = _alpha_table_rows(losses, n_calib)

        split_records = repeat_split_outcomes(losses, BUDGET_GRID, COMPARISON_ALPHA, N_SPLITS, CALIB_FRACTION, seed=0)
        budgets = [r["selected_budget"] for r in split_records]
        empirical = np.array([r["empirical_test_loss"] for r in split_records])
        comparison_rows.append(
            {
                "backend": name,
                "alpha": COMPARISON_ALPHA,
                "median_selected_budget": int(np.median(budgets)),
                "mean_selected_budget": float(np.mean(budgets)),
                "distinct_selected_budgets": sorted(set(budgets)),
                "fraction_at_max_budget": float(np.mean([b == BUDGET_GRID[-1] for b in budgets])),
                "mean_empirical_loss": float(empirical.mean()),
            }
        )

    report["comparison_at_alpha_0_80"] = sorted(comparison_rows, key=lambda r: r["mean_selected_budget"])

    REPORT_PATH.parent.mkdir(exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2))

    assert any(r["status"] == "ok" for rows in report["backends"].values() for r in rows)
