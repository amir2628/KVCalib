"""PyramidKV backend: a thin pass-through to `kvpress`'s `PyramidKVPress`.

PyramidKV (Cai et al., arXiv:2406.02069) allocates a larger per-layer token budget to
lower transformer layers and a smaller one to higher layers, using SnapKV-style
attention scoring within each layer's allocation. `kvpress` ships this as
`PyramidKVPress` (a subclass of `SnapKVPress`); this module does not reimplement or
modify the scoring or layer-budget logic, it only translates a token budget into the
`compression_ratio` that press expects, following the same pattern as `H2OBackend`.
"""

from __future__ import annotations


class PyramidKVBackend:
    """`Backend` implementation wrapping `kvpress.PyramidKVPress`."""

    name = "pyramidkv"

    def apply(self, model, budget: int, context_length: int):
        from kvpress import PyramidKVPress

        if budget >= context_length:
            compression_ratio = 0.0
        else:
            compression_ratio = 1.0 - (budget / context_length)
        # Same window_size clamp as SnapKVBackend -- PyramidKVPress inherits SnapKV's
        # score() and the same precondition (query length > window_size).
        window_size = min(64, max(1, context_length // 2))
        return PyramidKVPress(compression_ratio=compression_ratio, window_size=window_size)
