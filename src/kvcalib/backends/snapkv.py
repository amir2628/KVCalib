"""SnapKV backend: a thin pass-through to `kvpress`'s `SnapKVPress`.

SnapKV (Li et al., arXiv:2404.14469) scores cached tokens by the attention they
receive from a recent "observation window" of query positions and evicts the
lowest-scoring ones. `kvpress` ships this as `SnapKVPress`; this module does not
reimplement or modify the scoring logic, it only translates a token budget into the
`compression_ratio` that press expects, following the same pattern as `H2OBackend`.
"""

from __future__ import annotations


class SnapKVBackend:
    """`Backend` implementation wrapping `kvpress.SnapKVPress`."""

    name = "snapkv"

    def apply(self, model, budget: int, context_length: int):
        from kvpress import SnapKVPress

        if budget >= context_length:
            compression_ratio = 0.0
        else:
            compression_ratio = 1.0 - (budget / context_length)
        # SnapKVPress.score() requires the query length (== context_length during
        # prefill) to exceed window_size; the default (64) can exceed short prompts,
        # so it's clamped relative to context_length rather than left fixed -- this
        # is parameterizing the existing press correctly for its own precondition,
        # not new eviction logic.
        window_size = min(64, max(1, context_length // 2))
        return SnapKVPress(compression_ratio=compression_ratio, window_size=window_size)
