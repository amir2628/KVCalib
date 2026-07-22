"""`kvcalib` CLI: calibrate from a prompt file, inspect a saved guarantee."""

from __future__ import annotations

import json
from pathlib import Path

import typer

from kvcalib.backends import BACKEND_REGISTRY
from kvcalib.core.calibrator import Calibrator
from kvcalib.core.types import CalibrationPrompt
from kvcalib.losses import LOSS_REGISTRY
from kvcalib.persistence.state_store import load_state

app = typer.Typer(help="Calibrate and inspect distribution-free KV-cache eviction budgets.")


def _load_prompts(path: Path) -> list[CalibrationPrompt]:
    prompts = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                prompts.append(CalibrationPrompt.model_validate(json.loads(line)))
    return prompts


@app.command()
def calibrate(
    prompts: Path = typer.Option(..., help="JSONL file of CalibrationPrompt records."),
    model: str = typer.Option(..., help="Hugging Face model id or local path."),
    out: Path = typer.Option(..., help="Where to write the calibration state JSON."),
    backend: str = typer.Option("h2o", help=f"One of: {list(BACKEND_REGISTRY)}"),
    loss: str = typer.Option("exact_match", help=f"One of: {list(LOSS_REGISTRY)}"),
    alpha: float = typer.Option(0.05, help="Target expected accuracy loss."),
    budget_grid: str = typer.Option(..., help="Comma-separated candidate budgets, e.g. 64,128,256,512."),
    max_new_tokens: int = typer.Option(32, help="Max tokens generated per answer."),
) -> None:
    """Calibrate a cache budget from a JSONL prompt file and save the result."""
    if backend not in BACKEND_REGISTRY:
        raise typer.BadParameter(f"Unknown backend {backend!r}; expected one of {list(BACKEND_REGISTRY)}")
    if loss not in LOSS_REGISTRY:
        raise typer.BadParameter(f"Unknown loss {loss!r}; expected one of {list(LOSS_REGISTRY)}")

    from transformers import AutoModelForCausalLM, AutoTokenizer

    calibration_set = _load_prompts(prompts)
    tokenizer = AutoTokenizer.from_pretrained(model)
    hf_model = AutoModelForCausalLM.from_pretrained(model, attn_implementation="eager")
    hf_model.eval()

    calibrator = Calibrator(alpha=alpha, backend=BACKEND_REGISTRY[backend](), loss=LOSS_REGISTRY[loss]())
    grid = sorted(int(b) for b in budget_grid.split(","))
    result = calibrator.fit(calibration_set, hf_model, grid, tokenizer=tokenizer, max_new_tokens=max_new_tokens)
    calibrator.save(out)

    typer.echo(result.guarantee)
    typer.echo(f"Saved calibration state to {out}")


@app.command()
def check(state: Path = typer.Option(..., help="Calibration state JSON produced by `calibrate`.")) -> None:
    """Print the guarantee and risk curve from a saved calibration state."""
    result = load_state(state)
    typer.echo(result.guarantee)
    typer.echo("")
    typer.echo(f"{'budget':>10}  {'empirical_loss':>15}  {'corrected_risk':>15}")
    for point in result.risk_curve:
        marker = " <-- calibrated" if point.budget == result.calibrated_budget else ""
        typer.echo(f"{point.budget:>10}  {point.empirical_loss:>15.4f}  {point.corrected_risk:>15.4f}{marker}")


if __name__ == "__main__":
    app()
