import pytest

from kvcalib.losses.exact_match import ExactMatchLoss, normalize_answer


def test_exact_equality_is_a_match():
    loss = ExactMatchLoss()
    assert loss("Paris", "Paris") == 0.0


def test_containment_within_a_longer_generation_is_a_match():
    loss = ExactMatchLoss()
    assert loss("The county seat of McPherson County is McPherson.", "McPherson") == 0.0


def test_missing_content_is_not_a_match():
    loss = ExactMatchLoss()
    assert loss("The capital of France is Lyon.", "Paris") == 1.0


def test_normalization_ignores_case_punctuation_and_articles():
    assert normalize_answer("The Paris!") == normalize_answer("paris")


def test_none_reference_raises():
    loss = ExactMatchLoss()
    with pytest.raises(ValueError):
        loss("anything", None)


def test_empty_reference_raises():
    loss = ExactMatchLoss()
    with pytest.raises(ValueError):
        loss("anything", "   ")
