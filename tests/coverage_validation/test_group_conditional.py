"""Phase 3 step 4: real-task group-conditional (Mondrian) coverage validation.

Reuses the exact same H2O + multifieldqa_en pilot sample and cached loss matrix
`test_known_task.py` already validated (same model, same 39 records, same budget
grid), so this table is directly comparable to the pooled-only one it extends.

Grouping choice: multifieldqa_en, split into "short"/"long" context-length buckets
at the median (`pilot_task.context_length_groups`) -- multifieldqa_en has no
task-subcategory field of its own, so context length is the natural within-task
grouping variable available here, and it is exactly one of the two examples the
project brief names ("task category or context-length bucket").

hotpotqa is deliberately NOT used as a second "group" here. In this project
hotpotqa exists specifically as a distribution deliberately shifted away from
multifieldqa_en, for the broken-exchangeability negative control
(`test_negative_controls.py`) -- it is not a second stratum of one otherwise-
exchangeable population, which is the precondition Mondrian conformal prediction
requires within each group. Treating {multifieldqa_en, hotpotqa} as "groups" would
be testing distribution shift, not group-conditional calibration, and would
silently misrepresent what Mondrian's guarantee actually promises.

Report numbers land in docs/coverage_validation/group_conditional_coverage.md.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

from kvcalib.backends import H2OBackend
from kvcalib.core.validation import minimum_calibration_size

from .pilot_task import (
    compute_or_load_loss_matrix,
    context_length_groups,
    group_conditional_repeat_split_outcomes,
)

pytestmark = pytest.mark.gpu

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
BUDGET_GRID = [32, 64, 128, 256, 512, 1024, 4096]
MAX_DOC_TOKENS = 4000
N_PROMPTS = 39
CALIB_FRACTION = 0.7
N_SPLITS = 200
# Same alpha grid as test_known_task.py, for direct comparability -- see that file
# for why this model's own ~0.56 baseline loss makes 0.60/0.80 the only alphas with
# headroom for genuine (non-fallback) threshold selection even in the pooled case.
ALPHAS = [0.01, 0.05, 0.10, 0.20, 0.60, 0.80]

REPORT_PATH = Path(__file__).parent / "_cache" / "group_conditional_report.json"


@pytest.fixture(scope="module")
def model_and_tokenizer():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, attn_implementation="eager", dtype="float32")
    model.eval()
    return model, tokenizer


def _aggregate(losses: np.ndarray, groups: list[str], n_calib: int, group_by: str) -> list[dict]:
    out = []
    for alpha in ALPHAS:
        n_min = minimum_calibration_size(alpha)
        if n_calib < n_min:
            # Below the *pooled* floor entirely -- every group necessarily falls
            # back to lambda_max on the pooled set too; not worth per-group detail.
            out.append({"alpha": alpha, "status": "insufficient_pooled_data", "n_min": n_min})
            continue

        splits = group_conditional_repeat_split_outcomes(
            losses,
            groups,
            budget_grid=BUDGET_GRID,
            alpha=alpha,
            n_splits=N_SPLITS,
            calib_fraction=CALIB_FRACTION,
            seed=0,
            group_by=group_by,
        )
        per_group = defaultdict(lambda: {"fell_back": [], "not_fell_back": []})
        for split in splits:
            for group, g in split["groups"].items():
                bucket = "fell_back" if g["fell_back_to_global"] else "not_fell_back"
                per_group[group][bucket].append(g)

        group_rows = {}
        for group, buckets in per_group.items():
            row = {"n_splits_fell_back": len(buckets["fell_back"]), "n_splits_certified": len(buckets["not_fell_back"])}
            if buckets["not_fell_back"]:
                certified_losses = np.array([g["empirical_test_loss"] for g in buckets["not_fell_back"]])
                n_group_calib = np.mean([g["n_group_calib"] for g in buckets["not_fell_back"]])
                row["certified"] = {
                    "mean_n_group_calib": float(n_group_calib),
                    "mean_selected_budget": float(
                        np.mean([g["selected_budget"] for g in buckets["not_fell_back"]])
                    ),
                    "mean_empirical_loss": float(certified_losses.mean()),
                    "std_empirical_loss": float(certified_losses.std()),
                    "pass": bool(
                        certified_losses.mean()
                        <= alpha + 2 * certified_losses.std() / np.sqrt(len(certified_losses))
                    ),
                }
            if buckets["fell_back"]:
                fell_back_losses = np.array([g["empirical_test_loss"] for g in buckets["fell_back"]])
                row["fell_back"] = {
                    "mean_n_group_calib": float(np.mean([g["n_group_calib"] for g in buckets["fell_back"]])),
                    "mean_empirical_loss": float(fell_back_losses.mean()),
                    "note": "used the pooled (marginal) budget, not a group-specific guarantee",
                }
            group_rows[group] = row

        out.append({"alpha": alpha, "status": "ok", "n_min": n_min, "n_calib": n_calib, "groups": group_rows})
    return out


def test_group_conditional_coverage_table(model_and_tokenizer):
    model, tokenizer = model_and_tokenizer
    losses, records = compute_or_load_loss_matrix(
        task_name="multifieldqa_en",
        model=model,
        tokenizer=tokenizer,
        backend=H2OBackend(),
        budget_grid=BUDGET_GRID,
        n=N_PROMPTS,
        max_doc_tokens=MAX_DOC_TOKENS,
        require_full_context=True,
    )
    groups = context_length_groups(records, "multifieldqa_en")
    n_calib = int(round(losses.shape[0] * CALIB_FRACTION))

    rows = _aggregate(losses, groups, n_calib, group_by="context_length_bucket")

    REPORT_PATH.parent.mkdir(exist_ok=True)
    REPORT_PATH.write_text(
        json.dumps(
            {
                "task": "multifieldqa_en",
                "group_by": "context_length_bucket",
                "n_total": losses.shape[0],
                "n_calib": n_calib,
                "group_sizes": {g: int(np.sum(np.array(groups) == g)) for g in sorted(set(groups))},
                "rows": rows,
            },
            indent=2,
        )
    )

    certified_rows = [
        row["groups"][g]["certified"]
        for row in rows
        if row["status"] == "ok"
        for g in row["groups"]
        if "certified" in row["groups"][g]
    ]
    assert certified_rows, "expected at least one (alpha, group) combination to clear the per-group floor"
    assert any(r["pass"] for r in certified_rows)
