from datetime import datetime, timezone

from kvcalib.core.result import render_guarantee


def _render(fell_back: bool) -> str:
    return render_guarantee(
        backend="h2o",
        loss_fn="exact_match",
        alpha=0.05,
        budget=512,
        n_calibration=100,
        calibrated_at=datetime(2026, 7, 22, tzinfo=timezone.utc),
        fell_back_to_max_budget=fell_back,
    )


def test_non_fallback_guarantee_leads_with_the_bound():
    text = _render(fell_back=False)
    assert text.startswith("Expected exact_match accuracy loss")
    assert "exchangeable" in text


def test_fallback_guarantee_leads_with_the_caveat_not_the_bound():
    text = _render(fell_back=True)
    assert text.startswith("No budget in the provided grid was demonstrably certified")
    # The "Expected ... <= alpha" claim must not be the first thing a reader sees:
    # it's still present (the theorem does cover the fallback budget), but only
    # after the caveat explaining this budget wasn't demonstrated below alpha.
    fallback_notice_index = text.index("No budget in the provided grid")
    bound_claim_index = text.index("expected exact_match accuracy loss")
    assert fallback_notice_index < bound_claim_index


def test_fallback_guarantee_still_states_the_bound_and_caveat():
    text = _render(fell_back=True)
    assert "expected exact_match accuracy loss" in text
    assert "exchangeable" in text
