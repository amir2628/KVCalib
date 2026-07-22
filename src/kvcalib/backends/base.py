"""Thin protocol wrapping `kvpress` press objects -- no eviction logic lives here.

Deviation from the sketch in the project brief: `Backend.apply` also takes
`context_length`, not just `budget`. `kvpress` presses are parameterized by
`compression_ratio` (a fraction of tokens to drop), not by an absolute token budget,
so converting a fixed budget (e.g. "keep 512 tokens") into a ratio requires knowing
how long the specific prompt's context is. This is a necessary consequence of
`kvpress`'s actual control surface, not a redesign of it -- flagged here rather than
silently diverging from the brief.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class Backend(Protocol):
    """A `kvpress`-backed eviction backend, addressed by token budget."""

    name: str

    def apply(self, model, budget: int, context_length: int):
        """Return a `kvpress`-compatible press object configured at this budget.

        `budget` is the number of KV pairs to retain out of `context_length`. If
        `budget >= context_length`, the returned press should not evict anything.
        """
        ...
