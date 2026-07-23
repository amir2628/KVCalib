import pytest

from kvcalib import CalibrationPrompt, Calibrator
from kvcalib.core.validation import InsufficientCalibrationDataError
from kvcalib.monitor.aci import GuaranteeInvalidatedError
from kvcalib.monitor.streaming import StreamingCalibrator


class _FakeBackend:
    name = "fake"

    def apply(self, model, budget, context_length):
        raise AssertionError("Backend.apply should not be called when generate_with_budget is mocked")


def _install_fake_generation(monkeypatch, answer_for_budget):
    def fake_generate(model, tokenizer, backend, budget, prompt, max_new_tokens=32):
        return answer_for_budget(budget, prompt)

    monkeypatch.setattr("kvcalib.runtime.generation.generate_with_budget", fake_generate)


def _prompts(prefix, n):
    return [CalibrationPrompt(prompt=f"{prefix}{i}", reference_answer="yes") for i in range(n)]


def test_window_size_must_be_positive():
    calibrator = Calibrator(alpha=0.1, backend=_FakeBackend())
    with pytest.raises(ValueError):
        StreamingCalibrator(calibrator, window_size=0)


def test_observe_labeled_evicts_oldest_beyond_window_size():
    calibrator = Calibrator(alpha=0.1, backend=_FakeBackend())
    streaming = StreamingCalibrator(calibrator, window_size=3)
    for p in _prompts("p", 5):
        streaming.observe_labeled(p)
    assert [p.prompt for p in streaming._window] == ["p2", "p3", "p4"]


def test_observe_live_delegates_to_monitor_and_raises_on_drift():
    calibrator = Calibrator(alpha=0.2, backend=_FakeBackend())
    streaming = StreamingCalibrator(calibrator, window_size=10, gamma=0.1, drift_margin=0.25)
    with pytest.raises(GuaranteeInvalidatedError):
        for _ in range(100):
            streaming.observe_live(1.0)
    assert streaming.monitor.invalidated


def test_recalibrate_now_fits_on_current_window_only(monkeypatch):
    _install_fake_generation(monkeypatch, lambda budget, prompt: "yes" if budget >= 2 else "no")
    calibrator = Calibrator(alpha=0.1, backend=_FakeBackend())
    streaming = StreamingCalibrator(calibrator, window_size=25)
    for p in _prompts("p", 25):
        streaming.observe_labeled(p)
    # Push 25 more into the window -- the first 25 should have been evicted, so
    # recalibrate_now must only measure/fit on the 25 currently in the window.
    for p in _prompts("q", 25):
        streaming.observe_labeled(p)

    result = streaming.recalibrate_now(model=object(), budget_grid=[1, 2, 3], tokenizer=object())

    assert result.n_calibration == 25
    assert result.calibrated_budget == 2
    assert [p.prompt for p in streaming._window] == [f"q{i}" for i in range(25)]


def test_recalibrate_now_replaces_monitor_tracking_current_alpha_and_clears_invalidation(monkeypatch):
    _install_fake_generation(monkeypatch, lambda budget, prompt: "yes")
    calibrator = Calibrator(alpha=0.2, backend=_FakeBackend())
    streaming = StreamingCalibrator(calibrator, window_size=30, gamma=0.1, drift_margin=0.25)
    for p in _prompts("p", 30):
        streaming.observe_labeled(p)

    # Drive the monitor into an invalidated state before recalibrating.
    with pytest.raises(GuaranteeInvalidatedError):
        for _ in range(100):
            streaming.observe_live(1.0)
    assert streaming.monitor.invalidated
    old_monitor = streaming.monitor

    streaming.recalibrate_now(model=object(), budget_grid=[1, 2], tokenizer=object())

    assert streaming.monitor is not old_monitor
    assert not streaming.monitor.invalidated
    assert streaming.monitor.step == 0
    # The reset monitor tracks the calibrator's current alpha, not a stale value
    # carried over from the old monitor instance.
    assert streaming.monitor.target_alpha == calibrator.alpha == 0.2
    # A perfect round right after recalibration should not immediately re-raise.
    state = streaming.observe_live(0.0)
    assert state.step == 1


def test_recalibrate_now_raises_insufficient_data_for_a_too_small_window(monkeypatch):
    _install_fake_generation(monkeypatch, lambda budget, prompt: "yes")
    calibrator = Calibrator(alpha=0.05, backend=_FakeBackend())  # n_min = 20
    streaming = StreamingCalibrator(calibrator, window_size=3)
    for p in _prompts("p", 3):
        streaming.observe_labeled(p)

    with pytest.raises(InsufficientCalibrationDataError):
        streaming.recalibrate_now(model=object(), budget_grid=[1, 2], tokenizer=object())
