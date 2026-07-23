from datetime import datetime, timezone

from kvcalib.core.result import CalibrationResult, GroupCalibrationResult, RiskCurvePoint
from kvcalib.core.types import CalibrationPrompt
from kvcalib.persistence.audit_log import AuditRecord, append_audit_record, read_audit_log
from kvcalib.persistence.state_store import hash_calibration_set, load_state, save_state


def _sample_result() -> CalibrationResult:
    return CalibrationResult(
        backend="h2o",
        loss_fn="exact_match",
        alpha=0.05,
        calibrated_budget=512,
        n_calibration=340,
        guarantee="Expected exact_match accuracy loss ... <= 0.05.",
        calibrated_at=datetime(2026, 7, 22, tzinfo=timezone.utc),
        risk_curve=[
            RiskCurvePoint(budget=256, empirical_loss=0.12, corrected_risk=0.14),
            RiskCurvePoint(budget=512, empirical_loss=0.03, corrected_risk=0.045),
        ],
        fell_back_to_max_budget=False,
        calibration_set_hash="deadbeef",
    )


def test_state_round_trips_exactly(tmp_path):
    result = _sample_result()
    path = tmp_path / "calibration.json"
    save_state(result, path)
    loaded = load_state(path)
    assert loaded == result


def test_state_round_trips_with_group_results(tmp_path):
    result = _sample_result().model_copy(
        update={
            "group_results": {
                "qa": GroupCalibrationResult(
                    group="qa",
                    n_group=200,
                    calibrated_budget=384,
                    guarantee="Expected ... for group task='qa' ...",
                    risk_curve=[RiskCurvePoint(budget=384, empirical_loss=0.02, corrected_risk=0.03)],
                    fell_back_to_max_budget=False,
                    fell_back_to_global=False,
                ),
                "summarization": GroupCalibrationResult(
                    group="summarization",
                    n_group=10,
                    calibrated_budget=512,
                    guarantee="Falling back to the pooled guarantee ...",
                    risk_curve=[RiskCurvePoint(budget=512, empirical_loss=0.03, corrected_risk=0.045)],
                    fell_back_to_max_budget=False,
                    fell_back_to_global=True,
                ),
            }
        }
    )
    path = tmp_path / "calibration_grouped.json"
    save_state(result, path)
    loaded = load_state(path)
    assert loaded == result
    assert loaded.group_results["summarization"].fell_back_to_global


def test_calibration_set_hash_is_stable_and_content_sensitive():
    a = [CalibrationPrompt(prompt="x", reference_answer="y")]
    b = [CalibrationPrompt(prompt="x", reference_answer="y")]
    c = [CalibrationPrompt(prompt="x", reference_answer="z")]
    assert hash_calibration_set(a) == hash_calibration_set(b)
    assert hash_calibration_set(a) != hash_calibration_set(c)


def test_audit_log_append_and_read_round_trip(tmp_path):
    path = tmp_path / "audit.jsonl"
    r1 = AuditRecord(backend="h2o", budget=512, prompt_metadata={"task": "qa"})
    r2 = AuditRecord(backend="h2o", budget=256, prompt_metadata={"task": "summarization"})
    append_audit_record(path, r1)
    append_audit_record(path, r2)
    records = read_audit_log(path)
    assert [r.budget for r in records] == [512, 256]
    assert records[0].prompt_metadata == {"task": "qa"}


def test_audit_log_read_missing_file_returns_empty(tmp_path):
    assert read_audit_log(tmp_path / "does_not_exist.jsonl") == []
