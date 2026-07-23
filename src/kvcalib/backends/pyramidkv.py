"""PyramidKV backend: a thin pass-through to `kvpress`'s `PyramidKVPress`.

PyramidKV (Cai et al., arXiv:2406.02069) allocates a larger per-layer token budget to
lower transformer layers and a smaller one to higher layers, using SnapKV-style
attention scoring within each layer's allocation. `kvpress` ships this as
`PyramidKVPress` (a subclass of `SnapKVPress`); this module does not reimplement or
modify the scoring or layer-budget logic, it only translates a token budget into the
`compression_ratio` that press expects, following the same pattern as `H2OBackend`.

Known limitation, not fixable in this module: PyramidKV's per-layer budgets give each
transformer layer a genuinely different KV-cache length. `transformers`' non-flash
attention paths (`eager`, `sdpa`, `flex_attention`) build one causal mask, sized for
one assumed cache length, and reuse it unchanged across every layer -- generation
crashes whenever a prompt/budget combination produces non-uniform per-layer lengths
(this is common, not an edge case). Only `flash_attention_2`/`flash_attention_3` are
exempt, and both are hard-gated to CUDA/HIP/Cambricon-MLU hardware in `transformers`,
unavailable on Apple Silicon regardless of which attention kernel package is
installed. See `docs/monotonicity_reports/pyramidkv_exact_match.md` for the full
investigation (including why PyTorch 2.13's MPS FlexAttention and the `mps-flash-attn`
package were both ruled out, not just assumed incompatible). This backend is excluded
from Phase 2's coverage validation and cross-backend comparison as a result.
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
