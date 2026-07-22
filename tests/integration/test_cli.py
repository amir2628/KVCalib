from datetime import datetime, timezone

from typer.testing import CliRunner

from kvcalib.cli.main import app
from kvcalib.core.result import CalibrationResult, RiskCurvePoint
from kvcalib.persistence.state_store import save_state

runner = CliRunner()


def _sample_result() -> CalibrationResult:
    return CalibrationResult(
        backend="h2o",
        loss_fn="exact_match",
        alpha=0.05,
        calibrated_budget=512,
        n_calibration=150,
        guarantee="Expected exact_match accuracy loss ... <= 0.05, assuming calibration and live traffic are exchangeable.",
        calibrated_at=datetime(2026, 7, 22, tzinfo=timezone.utc),
        risk_curve=[
            RiskCurvePoint(budget=256, empirical_loss=0.20, corrected_risk=0.22),
            RiskCurvePoint(budget=512, empirical_loss=0.03, corrected_risk=0.045),
        ],
        fell_back_to_max_budget=False,
        calibration_set_hash="deadbeef",
    )


def test_check_prints_guarantee_and_risk_curve(tmp_path):
    state_path = tmp_path / "calibration.json"
    save_state(_sample_result(), state_path)

    result = runner.invoke(app, ["check", "--state", str(state_path)])

    assert result.exit_code == 0
    assert "exchangeable" in result.stdout
    assert "512" in result.stdout
    assert "<-- calibrated" in result.stdout


def test_calibrate_rejects_unknown_backend(tmp_path):
    prompts_path = tmp_path / "prompts.jsonl"
    prompts_path.write_text('{"prompt": "p", "reference_answer": "a"}\n')

    result = runner.invoke(
        app,
        [
            "calibrate",
            "--prompts",
            str(prompts_path),
            "--model",
            "unused/model",
            "--out",
            str(tmp_path / "out.json"),
            "--backend",
            "not-a-real-backend",
            "--budget-grid",
            "1,2",
        ],
    )

    assert result.exit_code != 0
