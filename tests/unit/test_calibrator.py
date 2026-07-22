import pytest

from kvcalib import CalibrationPrompt, Calibrator
from kvcalib.core.validation import InsufficientCalibrationDataError, MonotonicityViolationError


class _FakeBackend:
    """Minimal `Backend` implementation used to isolate calibrator tests from a real
    model/kvpress -- `apply` is intentionally never expected to be called, since
    `generate_with_budget` is monkeypatched out in these tests."""

    name = "fake"

    def apply(self, model, budget, context_length):
        raise AssertionError("Backend.apply should not be called when generate_with_budget is mocked")


def _install_fake_generation(monkeypatch, answer_for_budget):
    def fake_generate(model, tokenizer, backend, budget, prompt, max_new_tokens=32):
        return answer_for_budget(budget, prompt)

    monkeypatch.setattr("kvcalib.runtime.generation.generate_with_budget", fake_generate)


def test_fit_end_to_end_with_fake_generation(monkeypatch):
    # Budget < 2 always answers wrong; budget >= 2 always answers right.
    _install_fake_generation(monkeypatch, lambda budget, prompt: "yes" if budget >= 2 else "no")

    prompts = [CalibrationPrompt(prompt=f"p{i}", reference_answer="yes") for i in range(25)]
    backend = _FakeBackend()
    calibrator = Calibrator(alpha=0.1, backend=backend)

    result = calibrator.fit(prompts, model=object(), budget_grid=[3, 1, 2], tokenizer=object())

    assert calibrator.calibrated_budget == 2
    assert result.n_calibration == 25
    assert not result.fell_back_to_max_budget
    assert "exchangeable" in calibrator.guarantee
    assert [p.budget for p in result.risk_curve] == [1, 2, 3]


def test_fit_raises_on_insufficient_calibration_data(monkeypatch):
    _install_fake_generation(monkeypatch, lambda budget, prompt: "yes")
    prompts = [CalibrationPrompt(prompt="p", reference_answer="yes")] * 3  # far below n_min
    calibrator = Calibrator(alpha=0.05, backend=_FakeBackend())
    with pytest.raises(InsufficientCalibrationDataError):
        calibrator.fit(prompts, model=object(), budget_grid=[1, 2], tokenizer=object())


def test_fit_raises_on_monotonicity_violation(monkeypatch):
    # Budget 2 answers wrong more often than budget 1: loss increases with budget.
    def answer(budget, prompt):
        idx = int(prompt[1:])
        if budget == 1:
            return "yes"
        return "yes" if idx % 5 == 0 else "no"

    _install_fake_generation(monkeypatch, answer)
    prompts = [CalibrationPrompt(prompt=f"p{i}", reference_answer="yes") for i in range(30)]
    calibrator = Calibrator(alpha=0.2, backend=_FakeBackend())
    with pytest.raises(MonotonicityViolationError):
        calibrator.fit(prompts, model=object(), budget_grid=[1, 2], tokenizer=object())


def test_recalibrate_needs_only_prompts_and_backend(monkeypatch):
    _install_fake_generation(monkeypatch, lambda budget, prompt: "yes" if budget >= 2 else "no")
    prompts = [CalibrationPrompt(prompt=f"p{i}", reference_answer="yes") for i in range(25)]
    calibrator = Calibrator(alpha=0.1, backend=_FakeBackend())
    calibrator.fit(prompts, model=object(), budget_grid=[1, 2, 3], tokenizer=object())
    assert calibrator.calibrated_budget == 2

    new_prompts = [CalibrationPrompt(prompt=f"q{i}", reference_answer="yes") for i in range(25)]
    result = calibrator.recalibrate(new_prompts, model=object(), tokenizer=object())
    assert result.n_calibration == 25
    assert result.calibrated_budget == 2
    assert {p.budget for p in result.risk_curve} == {1, 2, 3}


def test_properties_raise_before_fit():
    calibrator = Calibrator(alpha=0.05, backend=_FakeBackend())
    with pytest.raises(RuntimeError):
        _ = calibrator.calibrated_budget
    with pytest.raises(RuntimeError):
        _ = calibrator.guarantee
