"""StreamingLLM backend: a thin pass-through to `kvpress`'s `StreamingLLMPress`.

StreamingLLM (Xiao et al., arXiv:2309.17453) keeps a small number of initial "attention
sink" tokens plus the most recent tokens, evicting everything in between. `kvpress`
ships this as `StreamingLLMPress`; this module does not reimplement or modify that
logic, it only translates a token budget into the `compression_ratio` that press
expects, following the same pattern as `H2OBackend`.
"""

from __future__ import annotations


class StreamingLLMBackend:
    """`Backend` implementation wrapping `kvpress.StreamingLLMPress`."""

    name = "streamingllm"

    def apply(self, model, budget: int, context_length: int):
        from kvpress import StreamingLLMPress

        if budget >= context_length:
            compression_ratio = 0.0
        else:
            compression_ratio = 1.0 - (budget / context_length)
        return StreamingLLMPress(compression_ratio=compression_ratio)
