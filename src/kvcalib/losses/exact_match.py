"""Exact-match degradation loss: loss(budget, x) = 1 - exact_match(generated, reference).

Per-prompt loss is measured against the prompt's ground-truth `reference_answer`, not
against the model's own full-cache output -- `CalibrationPrompt.reference_answer` is
the field this loss consumes, and "accuracy loss" is naturally a statement about
correctness against ground truth. Normalization follows the standard SQuAD-style
`exact_match` convention (lowercase, strip punctuation/articles, collapse whitespace)
so that trivial formatting differences don't count as accuracy loss.

`exact_match` here means containment -- the normalized reference must appear as a
substring of the normalized generation -- rather than full-string equality. A model
generating free-form continuations (not a fixed-length extractive span) routinely
wraps a correct answer in a complete sentence ("The county seat of McPherson County
is McPherson." vs. a reference of "McPherson"); requiring exact string equality would
count eviction-independent verbosity as an accuracy loss it isn't measuring. This
still requires the correct content to be present verbatim, which is the property
eviction can actually destroy -- it just doesn't also penalize phrasing.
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

    def __call__(self, generated: str, reference: str, full_budget_generated: str | None = None) -> float:
        """`full_budget_generated` is accepted but unused: this loss measures
        correctness against ground truth directly, not degradation relative to a
        no-eviction baseline (see `MetricDegradationLoss` for that). It's part of the
        signature so callers (`Calibrator._measure_losses`,
        `pilot_task.compute_or_load_loss_matrix`) can invoke every registered loss the
        same way regardless of which one is active.
        """
        if reference is None:
            raise ValueError(
                "ExactMatchLoss requires CalibrationPrompt.reference_answer to be set"
            )
        normalized_reference = normalize_answer(reference)
        if not normalized_reference:
            raise ValueError("ExactMatchLoss requires a non-empty reference_answer")
        return 0.0 if normalized_reference in normalize_answer(generated) else 1.0
