"""H2O backend: a thin pass-through to `kvpress`'s `ObservedAttentionPress`.

H2O (Zhang et al., arXiv:2306.14048) scores cached tokens by cumulative observed
attention ("heavy hitters") and evicts the lowest-scoring ones. `kvpress` ships this
as `ObservedAttentionPress`; this module does not reimplement or modify the scoring
logic, it only translates a token budget into the `compression_ratio` that press
expects. H2O's own approximation-ratio guarantee is about how well its greedy
algorithm approximates *its own* importance-score objective -- a separate claim from
the downstream task-accuracy bound KVCalib calibrates, see `docs/architecture.md`.
"""

from __future__ import annotations


class H2OBackend:
    """`Backend` implementation wrapping `kvpress.ObservedAttentionPress`."""

    name = "h2o"

    def apply(self, model, budget: int, context_length: int):
        from kvpress import ObservedAttentionPress

        if budget >= context_length:
            compression_ratio = 0.0
        else:
            compression_ratio = 1.0 - (budget / context_length)
        return ObservedAttentionPress(compression_ratio=compression_ratio)
