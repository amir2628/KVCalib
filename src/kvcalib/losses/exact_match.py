"""Exact-match degradation loss: loss(budget, x) = 1 - exact_match(generated, reference).

Per-prompt loss is measured against the prompt's ground-truth `reference_answer`, not
against the model's own full-cache output -- `CalibrationPrompt.reference_answer` is
the field this loss consumes, and "accuracy loss" is naturally a statement about
correctness against ground truth. Normalization follows the standard SQuAD-style
`exact_match` convention (lowercase, strip punctuation/articles, collapse whitespace)
so that trivial formatting differences don't count as accuracy loss.
"""

from __future__ import annotations

import re
import string


def normalize_answer(text: str) -> str:
    text = text.lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = " ".join(text.split())
    return text


class ExactMatchLoss:
    """Bounded-in-[0, 1] loss for use with `ConformalRiskControl`."""

    name = "exact_match"
    bound = 1.0

    def __call__(self, generated: str, reference: str) -> float:
        if reference is None:
            raise ValueError(
                "ExactMatchLoss requires CalibrationPrompt.reference_answer to be set"
            )
        return 0.0 if normalize_answer(generated) == normalize_answer(reference) else 1.0
