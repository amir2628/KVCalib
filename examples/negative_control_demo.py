"""Show the two mandatory negative controls failing/refusing honestly, interactively
and without GPU cost -- see tests/coverage_validation for the same checks run against
a real model and a real task, which is what the README's numbers come from.

This uses fabricated loss curves, clearly labeled as such, purely to demonstrate the
control flow: a real "broken exchangeability" or "broken monotonicity" case is only
meaningful when measured against a real model, which the GPU-tier test suite does.

Run with: python examples/negative_control_demo.py
"""

from __future__ import annotations

from kvcalib import CalibrationPrompt, Calibrator
from kvcalib.core.validation import MonotonicityViolationError


class _FabricatedBackend:
    """Not a real backend -- generation is replayed from a fabricated loss array
    below, so no model or kvpress press is ever actually invoked."""

    name = "fabricated"

    def apply(self, model, budget, context_length):
        raise AssertionError("apply() should not be reached in this demo")


def demo_broken_monotonicity() -> None:
    print("--- Negative control: broken monotonicity ---")
    budget_grid = [1, 2, 3, 4]
    # Fabricated: loss goes UP as budget grows from 2 to 3 -- the opposite of what
    # CRC's guarantee requires. A real instance of this is what the KL-divergence
    # loss (Phase 2, untested) is flagged as being at risk of; here it's forced by
    # construction to demonstrate the refusal path fast.
    fabricated_losses = {
        1: 0.9,
        2: 0.3,
        3: 0.6,  # <- violates non-increasing-in-budget
        4: 0.1,
    }

    n_prompts = 30

    def fake_generate(model, tokenizer, backend, budget, prompt, max_new_tokens=32):
        # Deterministically make exactly `fabricated_losses[budget] * n_prompts`
        # prompts wrong at this budget, by index, so the *population mean* loss at
        # each budget matches `fabricated_losses` exactly rather than depending on
        # per-prompt randomness.
        i = int(prompt[1:])
        n_wrong = round(fabricated_losses[budget] * n_prompts)
        return "wrong" if i < n_wrong else "correct"

    import kvcalib.runtime.generation as generation_module

    generation_module.generate_with_budget = fake_generate  # type: ignore[assignment]

    prompts = [CalibrationPrompt(prompt=f"p{i}", reference_answer="correct") for i in range(n_prompts)]
    calibrator = Calibrator(alpha=0.2, backend=_FabricatedBackend())
    try:
        calibrator.fit(prompts, model=object(), budget_grid=budget_grid, tokenizer=object())
        print("UNEXPECTED: calibration succeeded despite a broken loss curve")
    except MonotonicityViolationError as e:
        print(f"Correctly refused: {e}")


def demo_broken_exchangeability() -> None:
    print("\n--- Negative control: broken exchangeability (illustrative) ---")
    print(
        "A calibrated budget is only guaranteed for traffic that resembles the "
        "calibration set. tests/coverage_validation/test_negative_controls.py "
        "demonstrates this on real data: calibrating on single-hop QA "
        "(multifieldqa_en) and measuring realized loss on multi-hop QA over longer "
        "documents (hotpotqa) at the same calibrated budget -- see the README's "
        "coverage-validation table for the real, measured margin by which the "
        "guarantee breaks."
    )


if __name__ == "__main__":
    demo_broken_monotonicity()
    demo_broken_exchangeability()
