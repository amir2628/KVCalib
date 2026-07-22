"""One-off script: populate tests/coverage_validation/_cache with real model runs.

Run manually (not part of any test-time code path) whenever the pilot model, task
sample, or budget grid changes:

    python scripts/compute_pilot_loss_matrix.py

Both tasks share one BUDGET_GRID so that a budget index means the same token budget
in both matrices -- required for the broken-exchangeability negative control, which
looks up the *same* selected budget index in the other task's matrix.

`multifieldqa_en` uses `require_full_context=True`: only the (few) records whose
entire document already fits under MAX_DOC_TOKENS are used, so eviction is the only
thing that can remove needed information -- front-truncation would otherwise
sometimes remove the answer-bearing sentence itself, which showed up empirically as
near-ceiling loss at every budget, including "no eviction". `hotpotqa` is used only
as a deliberately shifted, harder distribution for the negative control, where
truncation-induced information loss is part of the intended shift, not a confound.

`hotpotqa`'s max_doc_tokens=4096 matches BUDGET_GRID's ceiling (not 1200, used in an
earlier version of this script) specifically so that a *compressed* budget selected
on multifieldqa_en (e.g. 1024 out of a much larger available document) represents
real eviction on hotpotqa too. At 1200, budget=1024 would only be evicting ~15% of an
already-truncated hotpotqa document -- barely eviction at all -- which would silently
undermine the one negative control that's supposed to demonstrate a specific
*compressed* budget failing elsewhere, not just "this model is worse at hotpotqa,
full stop."
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "tests" / "coverage_validation"))

from transformers import AutoModelForCausalLM, AutoTokenizer

from kvcalib.backends import H2OBackend
from pilot_task import compute_or_load_loss_matrix

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
BUDGET_GRID = [32, 64, 128, 256, 512, 1024, 4096]

TASKS = [
    dict(task_name="multifieldqa_en", n=39, max_doc_tokens=4000, require_full_context=True),
    dict(task_name="hotpotqa", n=60, max_doc_tokens=4096, require_full_context=False),
]


def main() -> None:
    print(f"Loading {MODEL_ID} ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, attn_implementation="eager", dtype="float32")
    model.eval()
    backend = H2OBackend()

    for task_kwargs in TASKS:
        t0 = time.time()
        print(f"Computing loss matrix for {task_kwargs} ...")
        losses, _ = compute_or_load_loss_matrix(
            model=model, tokenizer=tokenizer, backend=backend, budget_grid=BUDGET_GRID, **task_kwargs
        )
        print(
            f"  {task_kwargs['task_name']}: shape={losses.shape} "
            f"mean_loss_per_budget={losses.mean(axis=0)} ({time.time() - t0:.1f}s)"
        )


if __name__ == "__main__":
    main()
