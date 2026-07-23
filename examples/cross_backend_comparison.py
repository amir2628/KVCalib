"""Compare calibrated budgets across two eviction backends at the same target alpha.

Both `H2OBackend` and `SnapKVBackend` are real, library-shipped `Backend`
implementations (Phase 2 added `SnapKVBackend`, `PyramidKVBackend`, and
`StreamingLLMBackend` alongside Phase 1's `H2OBackend`) -- see
`docs/coverage_validation/cross_backend_comparison.md` for the real, repeat-split
validated version of this comparison, on real data, across all three
non-hardware-limited backends. This example is a small, fast, illustrative version
of the same idea for a tiny hand-written calibration set.

Run with: python examples/cross_backend_comparison.py
"""

from __future__ import annotations

from transformers import AutoModelForCausalLM, AutoTokenizer

from kvcalib import CalibrationPrompt, Calibrator
from kvcalib.backends import H2OBackend, SnapKVBackend

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

_ANSWER_SUFFIX = " Answer with just the city name, no extra words."
_FACTS = [
    ("France", "Paris"),
    ("Japan", "Tokyo"),
    ("Germany", "Berlin"),
    ("Italy", "Rome"),
    ("Canada", "Ottawa"),
    ("Egypt", "Cairo"),
    ("Australia", "Canberra"),
]


def _prompt(country: str, capital: str) -> str:
    return (
        f"Context: The capital of {country} is {capital}.\n"
        f"Question: What is the capital of {country}?{_ANSWER_SUFFIX}\nAnswer:"
    )


CALIBRATION_SET = [
    CalibrationPrompt(prompt=_prompt(country, capital), reference_answer=capital)
    for country, capital in _FACTS
] * 2


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, attn_implementation="eager")
    model.eval()

    budget_grid = [8, 16, 32, 64, 512]
    alpha = 0.1

    results = {}
    for backend in [H2OBackend(), SnapKVBackend()]:
        calibrator = Calibrator(alpha=alpha, backend=backend)
        calibrator.fit(CALIBRATION_SET, model, budget_grid=budget_grid, tokenizer=tokenizer)
        results[backend.name] = calibrator.calibrated_budget
        print(f"{backend.name}: calibrated_budget={calibrator.calibrated_budget}")

    best = min(results, key=results.get)
    print(f"\nAt alpha={alpha}, {best} achieves the smallest certified budget "
          f"(best compression): {results}")


if __name__ == "__main__":
    main()
