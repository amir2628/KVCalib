"""Real-task data loading for the coverage-validation suite.

Uses two LongBench (https://huggingface.co/datasets/zai-org/LongBench) subsets:
`multifieldqa_en` (single-document, single-hop QA -- the Phase 1 pilot task) and
`hotpotqa` (multi-document, multi-hop QA -- used only as a deliberately shifted
distribution for the broken-exchangeability negative control).

Documents are truncated to a fixed token budget before prompting, independent of
`kvpress`'s own `max_context_length` truncation, so that the question text at the end
of the prompt is never at risk of being cut off by truncation and so that wall-clock
cost per prompt is bounded and known ahead of time. This truncation is a deliberate,
documented compute-budget concession (see docs/monotonicity_reports and the README's
coverage-validation section) -- it reduces how much of each document the model can
draw on, not whether eviction's effect on the (truncated) context is measured
honestly.
"""

from __future__ import annotations

import io
import json
import random
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from huggingface_hub import hf_hub_download

from kvcalib.backends.base import Backend
from kvcalib.core.types import CalibrationPrompt
from kvcalib.losses.exact_match import ExactMatchLoss
from kvcalib.runtime.generation import generate_with_budget

CACHE_DIR = Path(__file__).parent / "_cache"

PROMPT_TEMPLATE = (
    "Read the following text and answer the question as briefly as possible, "
    "giving only the answer and no other words.\n\n{context}\n\nQuestion: {question}\nAnswer:"
)


def _load_longbench_task(task_name: str) -> list[dict[str, Any]]:
    zip_path = hf_hub_download("zai-org/LongBench", "data.zip", repo_type="dataset")
    with zipfile.ZipFile(zip_path) as zf, zf.open(f"data/{task_name}.jsonl") as f:
        return [json.loads(line) for line in io.TextIOWrapper(f, encoding="utf-8")]


def build_prompts(
    task_name: str,
    tokenizer: Any,
    n: int,
    max_doc_tokens: int,
    seed: int = 0,
    require_full_context: bool = False,
) -> list[CalibrationPrompt]:
    """Build a calibration sample from a LongBench task.

    `require_full_context=True` restricts the sample to records whose *entire*
    document already fits within `max_doc_tokens`, so nothing is truncated. This
    matters for a task used to measure eviction's effect specifically: front-
    truncating a document that's longer than the token budget can silently remove
    the very sentence the answer depends on, which would show up as high loss at
    every budget (a truncation artifact) rather than as a real eviction effect. When
    `False` (the default), every record is truncated to `max_doc_tokens` regardless
    -- appropriate for a deliberately shifted/harder distribution (e.g. the
    broken-exchangeability negative control), where losing information to
    truncation is an expected part of the shift, not a confound to avoid.
    """
    records = _load_longbench_task(task_name)
    if require_full_context:
        records = [
            r for r in records if len(tokenizer.encode(r["context"], add_special_tokens=False)) <= max_doc_tokens
        ]
        if len(records) < n:
            raise ValueError(
                f"Only {len(records)} {task_name!r} records fit within max_doc_tokens="
                f"{max_doc_tokens} without truncation; requested n={n}. Lower n, raise "
                f"max_doc_tokens, or set require_full_context=False."
            )
    rng = random.Random(seed)
    sample = rng.sample(records, k=min(n, len(records)))
    prompts = []
    for r in sample:
        doc_ids = tokenizer.encode(r["context"], add_special_tokens=False)[:max_doc_tokens]
        doc_text = tokenizer.decode(doc_ids)
        text = PROMPT_TEMPLATE.format(context=doc_text, question=r["input"])
        prompts.append(
            CalibrationPrompt(
                prompt=text,
                reference_answer=r["answers"][0],
                metadata={"task": task_name, "id": r["_id"]},
            )
        )
    return prompts


def compute_or_load_loss_matrix(
    *,
    task_name: str,
    model: Any,
    tokenizer: Any,
    backend: Backend,
    budget_grid: list[int],
    n: int,
    max_doc_tokens: int,
    max_new_tokens: int = 24,
    seed: int = 0,
    force: bool = False,
    require_full_context: bool = False,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Real model + real `kvpress` backend loss matrix, cached to disk by content key.

    Returns (losses, records) where losses has shape (n, len(budget_grid)) and
    records[i] carries the reference answer, per-budget generations, and metadata
    for prompt i -- kept so the monotonicity report and README table can cite actual
    generations, not just aggregate numbers.
    """
    CACHE_DIR.mkdir(exist_ok=True)
    tag = "full" if require_full_context else "trunc"
    cache_path = CACHE_DIR / f"{task_name}_{backend.name}_n{n}_maxdoc{max_doc_tokens}_{tag}_seed{seed}.json"
    if cache_path.exists() and not force:
        data = json.loads(cache_path.read_text())
        if data["budget_grid"] == list(budget_grid):
            return np.array(data["losses"]), data["records"]

    prompts = build_prompts(
        task_name,
        tokenizer,
        n=n,
        max_doc_tokens=max_doc_tokens,
        seed=seed,
        require_full_context=require_full_context,
    )
    loss_fn = ExactMatchLoss()
    losses = np.zeros((len(prompts), len(budget_grid)))
    records = []
    for i, p in enumerate(prompts):
        generations = {}
        for k, budget in enumerate(budget_grid):
            generated = generate_with_budget(
                model, tokenizer, backend, budget, p.prompt, max_new_tokens=max_new_tokens
            )
            losses[i, k] = loss_fn(generated, p.reference_answer)
            generations[str(budget)] = generated
        records.append(
            {"reference": p.reference_answer, "generations": generations, "metadata": p.metadata}
        )

    cache_path.write_text(
        json.dumps({"budget_grid": list(budget_grid), "losses": losses.tolist(), "records": records}, indent=2)
    )
    return losses, records
