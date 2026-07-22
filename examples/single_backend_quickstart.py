"""End-to-end quickstart: calibrate H2O against a real model, then generate under the
calibrated budget.

This uses a deliberately tiny, hand-written calibration set so the example runs in
seconds on a laptop -- it demonstrates the mechanics, not a rigorous guarantee. For a
real deployment, calibrate on hundreds of prompts representative of your actual
traffic; see tests/coverage_validation for what that looks like against a real task
with real repeat-split numbers.

Run with: python examples/single_backend_quickstart.py
"""

from __future__ import annotations

from transformers import AutoModelForCausalLM, AutoTokenizer

from kvcalib import CalibrationPrompt, Calibrator
from kvcalib.backends import H2OBackend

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
] * 2  # repeated to clear the minimum-n guard at alpha=0.1 (n_min = 10); see docstring.


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, attn_implementation="eager")
    model.eval()

    calibrator = Calibrator(alpha=0.1, backend=H2OBackend())
    calibrator.fit(CALIBRATION_SET, model, budget_grid=[8, 16, 32, 64, 512], tokenizer=tokenizer)
    calibrator.save("calibration.json")
    print(calibrator.guarantee)

    # --- at deploy time ---
    reloaded = Calibrator.load("calibration.json")
    cache = reloaded.risk_controlled_cache()  # drop-in kvpress press at the calibrated budget

    from kvpress import KVPressTextGenerationPipeline

    pipe = KVPressTextGenerationPipeline(model=model, tokenizer=tokenizer)
    result = pipe(
        "Context: The capital of Spain is Madrid.",
        question=f"What is the capital of Spain?{_ANSWER_SUFFIX}",
        press=cache,
        max_new_tokens=10,
    )
    print("Generated:", result["answer"])


if __name__ == "__main__":
    main()
