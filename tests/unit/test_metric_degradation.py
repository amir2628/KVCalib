import pytest

from kvcalib.losses.metric_degradation import MetricDegradationLoss, token_f1


def test_token_f1_perfect_match_is_one():
    assert token_f1("Paris", "paris!") == 1.0


def test_token_f1_no_overlap_is_zero():
    assert token_f1("Lyon", "Paris") == 0.0


def test_token_f1_partial_overlap_between_zero_and_one():
    score = token_f1("Paris is the capital city", "The capital of France is Paris")
    assert 0.0 < score < 1.0


def test_no_degradation_when_budget_score_matches_full_budget_score():
    loss = MetricDegradationLoss()
    assert loss("Paris", "Paris", full_budget_generated="Paris") == 0.0


def test_full_degradation_when_budget_score_is_zero_and_full_budget_was_perfect():
    loss = MetricDegradationLoss()
    assert loss("Lyon", "Paris", full_budget_generated="Paris") == 1.0


def test_zero_loss_when_full_budget_itself_scored_zero():
    # The model's own ceiling on this prompt, not eviction's fault -- must not divide
    # by zero or report degradation that doesn't exist.
    loss = MetricDegradationLoss()
    assert loss("Lyon", "Paris", full_budget_generated="Berlin") == 0.0


def test_partial_degradation_is_between_zero_and_one():
    loss = MetricDegradationLoss()
    result = loss(
        "Paris is a city",
        "The capital of France is Paris",
        full_budget_generated="Paris is the capital city of France",
    )
    assert 0.0 < result < 1.0


def test_budget_score_better_than_full_budget_clips_to_zero():
    loss = MetricDegradationLoss()
    result = loss(
        "The capital of France is Paris",
        "The capital of France is Paris",
        full_budget_generated="Paris",
    )
    assert result == 0.0


def test_none_reference_raises():
    loss = MetricDegradationLoss()
    with pytest.raises(ValueError):
        loss("anything", None, full_budget_generated="anything")


def test_empty_reference_raises():
    loss = MetricDegradationLoss()
    with pytest.raises(ValueError):
        loss("anything", "   ", full_budget_generated="anything")


def test_missing_full_budget_generated_raises():
    loss = MetricDegradationLoss()
    with pytest.raises(ValueError):
        loss("anything", "Paris")
