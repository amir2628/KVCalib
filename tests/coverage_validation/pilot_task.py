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


def _score_records(records: list[dict[str, Any]], budget_grid: list[int], loss_fn: Any) -> np.ndarray:
    """Apply `loss_fn` to already-generated text, using the largest grid budget's
    generation as the no-eviction baseline every loss call receives (ignored by
    losses, such as `ExactMatchLoss`, that don't need one)."""
    max_budget_key = str(max(budget_grid))
    losses = np.zeros((len(records), len(budget_grid)))
    for i, r in enumerate(records):
        full_budget_generated = r["generations"][max_budget_key]
        for k, budget in enumerate(budget_grid):
            generated = r["generations"][str(budget)]
            losses[i, k] = loss_fn(generated, r["reference"], full_budget_generated=full_budget_generated)
    return losses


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
    loss: Any = None,
    checkpoint_every: int = 1,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Real model + real `kvpress` backend loss matrix, cached to disk by content key.

    Returns (losses, records) where losses has shape (n, len(budget_grid)) and
    records[i] carries the reference answer, per-budget generations, and metadata
    for prompt i -- kept so the monotonicity report and README table can cite actual
    generations, not just aggregate numbers.

    The cache key does not include the loss function: what's expensive and worth
    caching is real model generation (backend/task/n/seed-dependent), not the loss
    value, which is a cheap post-hoc function of already-generated text vs.
    reference. `loss` defaults to `ExactMatchLoss()` for backward compatibility;
    passing a different loss (e.g. `MetricDegradationLoss()`) against an
    already-cached backend/task/n combination recomputes the loss matrix from the
    cached generations instead of re-running the model.

    Checkpointing: the cache file is written after every `checkpoint_every`
    completed prompts (default: every single prompt), not only once at the end of
    the full loop -- real generation for a large `n` can run for hours, and losing
    all of it to an interruption partway through is a real cost, not a
    hypothetical one. A partial cache (fewer records than `n`) is resumed from
    rather than restarted: `build_prompts` is deterministic given the same
    `task_name`/`n`/`seed` (and the underlying LongBench dataset, which is
    static), so re-deriving the full prompt list and skipping the prompts already
    present in the partial cache is safe -- but only after checking each cached
    record's `metadata.id` against the freshly-rebuilt prompt at that index, so a
    changed seed/task/dataset revision raises rather than silently resuming from a
    mismatched cache.
    """
    loss_fn = loss or ExactMatchLoss()
    CACHE_DIR.mkdir(exist_ok=True)
    tag = "full" if require_full_context else "trunc"
    cache_path = CACHE_DIR / f"{task_name}_{backend.name}_n{n}_maxdoc{max_doc_tokens}_{tag}_seed{seed}.json"

    cached_records: list[dict[str, Any]] = []
    if cache_path.exists() and not force:
        data = json.loads(cache_path.read_text())
        if data["budget_grid"] == list(budget_grid):
            cached_records = data["records"]
            if len(cached_records) >= n:
                return _score_records(cached_records[:n], budget_grid, loss_fn), cached_records[:n]

    prompts = build_prompts(
        task_name,
        tokenizer,
        n=n,
        max_doc_tokens=max_doc_tokens,
        seed=seed,
        require_full_context=require_full_context,
    )
    for i, r in enumerate(cached_records):
        if r["metadata"]["id"] != prompts[i].metadata["id"]:
            raise ValueError(
                f"Partial cache at {cache_path} does not match the current prompt sample "
                f"at index {i} (cached id={r['metadata']['id']!r}, expected "
                f"id={prompts[i].metadata['id']!r}) -- refusing to resume from a mismatched "
                f"cache. Delete the cache file or confirm task/n/seed haven't changed."
            )

    records = list(cached_records)
    for i in range(len(records), len(prompts)):
        p = prompts[i]
        generations = {
            str(budget): generate_with_budget(
                model, tokenizer, backend, budget, p.prompt, max_new_tokens=max_new_tokens
            )
            for budget in budget_grid
        }
        records.append(
            {"reference": p.reference_answer, "generations": generations, "metadata": p.metadata}
        )
        if (i + 1) % checkpoint_every == 0 or (i + 1) == len(prompts):
            cache_path.write_text(json.dumps({"budget_grid": list(budget_grid), "records": records}, indent=2))

    losses = _score_records(records, budget_grid, loss_fn)
    return losses, records


def context_length_groups(records: list[dict[str, Any]], task_name: str) -> list[str]:
    """Assign each cached record a "short"/"long" context-length-bucket label.

    multifieldqa_en carries no task-subcategory field of its own (`all_classes` is
    null -- that field is only populated for classification-style LongBench tasks),
    so context length is the natural within-task grouping variable the project brief
    points at ("task category or context-length bucket"). The cached loss-matrix
    records only carry `{"task", "id"}` metadata (raw document text is not kept in
    the cache), so this re-fetches the source LongBench task and joins by `_id` to
    recover each record's real (untruncated) context length, then splits at the
    median among the records actually present in the cached sample. This is valid
    specifically because these caches were built with `require_full_context=True`
    (see `test_known_task.py`/`test_cross_backend.py`): every record's full document
    already fit under `max_doc_tokens`, so the raw context length is not a
    truncation artifact.
    """
    source = {r["_id"]: r for r in _load_longbench_task(task_name)}
    lengths = [len(source[r["metadata"]["id"]]["context"]) for r in records]
    median = float(np.median(lengths))
    return ["short" if length <= median else "long" for length in lengths]


def group_conditional_repeat_split_outcomes(
    losses: np.ndarray,
    groups: list[Any],
    budget_grid: list[int],
    alpha: float,
    n_splits: int,
    calib_fraction: float,
    seed: int,
    group_by: str = "context_length_bucket",
) -> list[dict[str, Any]]:
    """Group-conditional analogue of `repeat_split_outcomes`: same repeat-split
    protocol over one fixed, real loss matrix, but selecting with
    `MondrianRiskControl` instead of plain CRC, so each split reports both the
    pooled outcome and every group's own outcome (including whether that group fell
    back to the pooled result for lacking enough of its own calibration data).

    Returns one record per split: `pooled_selected_budget`, `pooled_fell_back_to_max`,
    and `groups`, a `{group: {...}}` mapping with that group's calibration count,
    selected budget, fallback flag, and the empirical loss measured on exactly the
    held-out test prompts belonging to that group.
    """
    from kvcalib.core.risk_control import MondrianRiskControl

    groups_arr = np.asarray(groups, dtype=object)
    n = losses.shape[0]
    n_calib = int(round(n * calib_fraction))
    rng = np.random.default_rng(seed)
    method = MondrianRiskControl(group_by=group_by)
    records = []
    for _ in range(n_splits):
        perm = rng.permutation(n)
        calib_idx, test_idx = perm[:n_calib], perm[n_calib:]
        outcome = method.select(
            budget_grid, losses[calib_idx], alpha, groups=list(groups_arr[calib_idx])
        )
        test_groups = groups_arr[test_idx]
        group_results = {}
        for group, go in outcome.group_outcomes.items():
            group_test_idx = test_idx[test_groups == group]
            if group_test_idx.size == 0:
                continue
            group_results[group] = {
                "n_group_calib": go.n_group,
                "selected_budget": go.selected_budget,
                "fell_back_to_global": go.fell_back_to_global,
                "n_test": int(group_test_idx.size),
                "empirical_test_loss": float(losses[group_test_idx, go.selected_index].mean()),
            }
        records.append(
            {
                "pooled_selected_budget": outcome.selected_budget,
                "pooled_fell_back_to_max": outcome.fell_back_to_max,
                "groups": group_results,
            }
        )
    return records


def repeat_split_outcomes(
    losses: np.ndarray,
    budget_grid: list[int],
    alpha: float,
    n_splits: int,
    calib_fraction: float,
    seed: int,
) -> list[dict[str, Any]]:
    """Repeatedly resample calibration/held-out splits from one real, measured loss
    matrix and run CRC on each split.

    Returns one record per split with the selected budget, whether CRC fell back to
    the largest grid budget, and the realized (held-out) empirical loss -- the shared
    building block for both a single-backend repeat-split coverage table
    (`test_known_task.py`'s per-alpha rows) and a cross-backend comparison at a fixed
    alpha (`test_cross_backend.py`), so both read the same real, measured matrix the
    same way and differ only in what they aggregate from it.
    """
    from kvcalib.core.risk_control import ConformalRiskControl

    n = losses.shape[0]
    n_calib = int(round(n * calib_fraction))
    rng = np.random.default_rng(seed)
    crc = ConformalRiskControl()
    records = []
    for _ in range(n_splits):
        perm = rng.permutation(n)
        calib_idx, test_idx = perm[:n_calib], perm[n_calib:]
        outcome = crc.select(budget_grid, losses[calib_idx], alpha)
        records.append(
            {
                "selected_budget": outcome.selected_budget,
                "fell_back_to_max": outcome.fell_back_to_max,
                "empirical_test_loss": float(losses[test_idx, outcome.selected_index].mean()),
            }
        )
    return records
