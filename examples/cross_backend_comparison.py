"""Compare calibrated budgets across two eviction backends at the same target alpha.

Phase 1 ships only `H2OBackend` as a library-level `Backend` -- `SnapKVBackend` and
friends are Phase 2 (see the project roadmap). To show what a cross-backend
comparison looks like without waiting for that, this example defines a second,
example-only `Backend` around `kvpress.SnapKVPress` directly, using nothing but the
public `Backend` protocol. It is not shipped as part of the library.

Run with: python examples/cross_backend_comparison.py
"""

from __future__ import annotations

from dataclasses import dataclass

from transformers import AutoModelForCausalLM, AutoTokenizer

from kvcalib import CalibrationPrompt, Calibrator
from kvcalib.backends import H2OBackend

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"


@dataclass
class _ExampleSnapKVBackend:
    """Example-only `Backend`: thin pass-through to `kvpress.SnapKVPress`.

    Not part of the library's `backends/` package -- see module docstring.
    """

    name: str = "snapkv-example"

    def apply(self, model, budget: int, context_length: int):
        from kvpress import SnapKVPress

        ratio = 0.0 if budget >= context_length else 1.0 - (budget / context_length)
        # SnapKV scores tokens using an "observation window" of the most recent
        # window_size query positions; it must be shorter than the (tiny) prompts
        # this example uses, unlike the default window_size=64.
        window_size = min(64, max(1, context_length // 2))
        return SnapKVPress(compression_ratio=ratio, window_size=window_size)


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
    for backend in [H2OBackend(), _ExampleSnapKVBackend()]:
        calibrator = Calibrator(alpha=alpha, backend=backend)
        calibrator.fit(CALIBRATION_SET, model, budget_grid=budget_grid, tokenizer=tokenizer)
        results[backend.name] = calibrator.calibrated_budget
        print(f"{backend.name}: calibrated_budget={calibrator.calibrated_budget}")

    best = min(results, key=results.get)
    print(f"\nAt alpha={alpha}, {best} achieves the smallest certified budget "
          f"(best compression): {results}")


if __name__ == "__main__":
    main()
