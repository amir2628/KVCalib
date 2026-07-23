"""Metric-degradation loss: normalized relative token-F1 degradation vs. this same
prompt's own full-budget (no-eviction) score.

`ExactMatchLoss` measures correctness against ground truth directly, which means its
floor at any budget -- including "no eviction at all" -- is the model's own baseline
inaccuracy on the task (see docs/monotonicity_reports/h2o_exact_match.md's "loss
floor" discussion: Qwen2.5-0.5B-Instruct gets ~56% of multifieldqa_en right even at
budget=4096, i.e. with nothing evicted). That floor isn't eviction's fault and isn't
something a budget-selection procedure can improve, but it does cap what alpha
targets are reachable and what a coverage-validation table can show.

This loss asks a narrower question instead: relative to what this same backend would
have scored on this same prompt with no eviction, how much did eviction cost? A
prompt the model would answer wrong regardless of budget contributes 0 loss at every
budget once eviction stops making the answer *worse* than the no-eviction case --
this isolates eviction's effect from the model's own ceiling on the task, which
`ExactMatchLoss` cannot do since it has no notion of a per-prompt baseline to measure
against.

Token-F1 (SQuAD-style precision/recall over normalized answer tokens) is used as the
underlying overlap metric rather than ROUGE-L (the project brief's other suggested
choice): the CRC paper's own worked example calibrates a monotone, bounded token-F1
loss (see KVCALIB_PROJECT_SPEC.md Sec. 1), so token-F1 maps directly onto the
literature this project is already built against, and ROUGE-L's longest-common-
subsequence computation would add complexity with no evidence yet that it behaves
differently enough on this task to be worth it.
"""

from __future__ import annotations

from collections import Counter

from kvcalib.losses.exact_match import normalize_answer


def token_f1(prediction: str, reference: str) -> float:
    """SQuAD-style token-overlap F1 between normalized `prediction` and `reference`."""
    pred_tokens = normalize_answer(prediction).split()
    ref_tokens = normalize_answer(reference).split()
    if not pred_tokens or not ref_tokens:
        return float(pred_tokens == ref_tokens)
    common = Counter(pred_tokens) & Counter(ref_tokens)
    n_common = sum(common.values())
    if n_common == 0:
        return 0.0
    precision = n_common / len(pred_tokens)
    recall = n_common / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


class MetricDegradationLoss:
    """Bounded-in-[0, 1] loss for use with `ConformalRiskControl`.

    loss = 0 whenever this budget's token-F1 is at or above the full-budget token-F1
    for this prompt (no degradation, or eviction got lucky), and whenever the
    full-budget score is itself already 0 (nothing left to degrade -- the model's own
    ceiling on this prompt, not eviction's fault). Otherwise
    loss = (full_score - budget_score) / full_score, which lands in (0, 1] since
    budget_score >= 0.
    """

    name = "metric_degradation"
    bound = 1.0

    def __call__(self, generated: str, reference: str, full_budget_generated: str | None = None) -> float:
        if reference is None:
            raise ValueError("MetricDegradationLoss requires CalibrationPrompt.reference_answer to be set")
        if not normalize_answer(reference):
            raise ValueError("MetricDegradationLoss requires a non-empty reference_answer")
        if full_budget_generated is None:
            raise ValueError(
                "MetricDegradationLoss requires full_budget_generated -- this backend's own "
                "generation at the largest budget in the calibration grid, for this same "
                "prompt -- since it measures degradation relative to that, not to the "
                "reference directly."
            )
        full_score = token_f1(full_budget_generated, reference)
        if full_score <= 0.0:
            return 0.0
        budget_score = token_f1(generated, reference)
        degradation = (full_score - budget_score) / full_score
        return min(max(degradation, 0.0), 1.0)
