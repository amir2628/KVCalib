"""Shared helper for running a `kvpress`-backed generation at a given budget.

Used both during calibration (to measure loss at each grid point) and at deploy time
(via `risk_controlled_cache`, and in `examples/`). Requires the `kvpress` extra.
"""

from __future__ import annotations

from typing import Any

from kvcalib.backends.base import Backend


def generate_with_budget(
    model: Any,
    tokenizer: Any,
    backend: Backend,
    budget: int,
    prompt: str,
    max_new_tokens: int = 32,
) -> str:
    """Apply `backend` at `budget` to `prompt` and return the generated answer.

    Context length is estimated by tokenizing `prompt` directly. `kvpress`'s pipeline
    may wrap the prompt in a chat template before tokenizing internally, which can
    shift the true context length by a handful of special tokens -- an acceptable
    approximation for selecting a compression ratio, since budgets are compared on a
    coarse grid, not to single-token precision.

    `context` must be passed positionally into the pipeline call, not as a
    `context=...` keyword: `transformers.Pipeline.__call__` binds its own required
    `inputs` positional parameter to this pipeline's `preprocess(context, ...)`, and a
    `context=` keyword does not satisfy that binding.
    """
    from kvpress import KVPressTextGenerationPipeline

    context_length = len(tokenizer.encode(prompt, add_special_tokens=False))
    press = backend.apply(model, budget, context_length)
    pipe = KVPressTextGenerationPipeline(model=model, tokenizer=tokenizer)
    result = pipe(prompt, question="", press=press, max_new_tokens=max_new_tokens)
    return result["answer"]
