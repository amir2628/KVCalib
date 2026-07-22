"""A calibrated, drop-in `kvpress` press: fixed token budget, per-prompt ratio.

`kvpress` presses are parameterized by `compression_ratio` (a fraction of the cache to
drop), fixed once at construction. KVCalib calibrates an absolute token *budget*
instead, and the ratio that corresponds to a given budget depends on each prompt's
own context length -- so a single calibrated budget cannot be baked into one static
`compression_ratio` the way a normal press is built.

`RiskControlledCache` resolves this by subclassing `kvpress.BasePress` and overriding
only `compress()`: at each layer's forward hook, it reads the actual cached sequence
length off the key tensor it is handed (`keys.shape[2]`), asks the wrapped `Backend`
for a press configured for *that* context length at the calibrated budget, and
delegates the entire eviction decision to that press's own `compress()`. No scoring
or eviction logic is implemented here -- every candidate token is ranked and dropped
entirely inside the backend's own (i.e. `kvpress`'s own) press.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from kvpress import BasePress

from kvcalib.backends.base import Backend


@dataclass
class RiskControlledCache(BasePress):
    backend: Backend
    budget: int
    _model_ref: Any = field(default=None, repr=False, compare=False)

    def post_init_from_model(self, model):
        self._model_ref = model

    def compress(self, module, hidden_states, keys, values, attentions, kwargs):
        context_length = keys.shape[2]
        underlying = self.backend.apply(self._model_ref, self.budget, context_length)
        return underlying.compress(module, hidden_states, keys, values, attentions, kwargs)
