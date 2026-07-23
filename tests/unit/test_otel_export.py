from datetime import datetime, timezone

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.sdk.trace.export import SimpleSpanProcessor

from kvcalib.core.result import CalibrationResult, GroupCalibrationResult, RiskCurvePoint
from kvcalib.persistence.audit_log import AuditRecord
from kvcalib.telemetry.otel_export import export_calibration_span, export_generation_event

# OTel only allows the global TracerProvider to be set once per process (by design,
# to prevent runtime provider swapping) -- so tests share one provider/exporter and
# reset the exporter's captured spans between tests instead of swapping providers.
_EXPORTER = InMemorySpanExporter()
_PROVIDER = TracerProvider()
_PROVIDER.add_span_processor(SimpleSpanProcessor(_EXPORTER))
trace.set_tracer_provider(_PROVIDER)


@pytest.fixture(autouse=True)
def _clear_spans():
    _EXPORTER.clear()
    yield
    _EXPORTER.clear()


def _sample_result(group_results=None) -> CalibrationResult:
    return CalibrationResult(
        backend="h2o",
        loss_fn="exact_match",
        alpha=0.1,
        calibrated_budget=512,
        n_calibration=40,
        guarantee="Expected exact_match accuracy loss ... <= 0.1.",
        calibrated_at=datetime(2026, 7, 24, tzinfo=timezone.utc),
        risk_curve=[RiskCurvePoint(budget=512, empirical_loss=0.05, corrected_risk=0.08)],
        fell_back_to_max_budget=False,
        calibration_set_hash="deadbeef",
        group_results=group_results,
    )


def test_export_calibration_span_records_pooled_attributes():
    result = _sample_result()
    export_calibration_span(result)

    spans = _EXPORTER.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "kvcalib.calibrate"
    assert span.attributes["kvcalib.backend"] == "h2o"
    assert span.attributes["kvcalib.loss_fn"] == "exact_match"
    assert span.attributes["kvcalib.alpha"] == 0.1
    assert span.attributes["kvcalib.n_calibration"] == 40
    assert span.attributes["kvcalib.calibrated_budget"] == 512
    assert span.attributes["kvcalib.fell_back_to_max_budget"] is False
    assert span.attributes["kvcalib.calibration_set_hash"] == "deadbeef"
    assert span.attributes["kvcalib.guarantee"] == result.guarantee


def test_export_calibration_span_emits_one_child_span_per_group():
    group_results = {
        "short": GroupCalibrationResult(
            group="short",
            n_group=20,
            calibrated_budget=256,
            guarantee="short group guarantee text",
            risk_curve=[],
            fell_back_to_max_budget=False,
            fell_back_to_global=False,
        ),
        "long": GroupCalibrationResult(
            group="long",
            n_group=5,
            calibrated_budget=512,
            guarantee="long group fell back to pooled",
            risk_curve=[],
            fell_back_to_max_budget=False,
            fell_back_to_global=True,
        ),
    }
    export_calibration_span(_sample_result(group_results=group_results))

    spans = _EXPORTER.get_finished_spans()
    # Exporter records finished spans in finish order: children before parent.
    group_spans = [s for s in spans if s.name == "kvcalib.group_result"]
    parent_spans = [s for s in spans if s.name == "kvcalib.calibrate"]
    assert len(group_spans) == 2
    assert len(parent_spans) == 1

    by_group = {s.attributes["kvcalib.group"]: s for s in group_spans}
    assert by_group["short"].attributes["kvcalib.group.n"] == 20
    assert by_group["short"].attributes["kvcalib.group.calibrated_budget"] == 256
    assert by_group["short"].attributes["kvcalib.group.fell_back_to_global"] is False
    assert by_group["long"].attributes["kvcalib.group.fell_back_to_global"] is True

    # Child spans should be nested under the parent span in the same trace.
    parent_ctx = parent_spans[0].get_span_context()
    for gs in group_spans:
        assert gs.parent.span_id == parent_ctx.span_id
        assert gs.context.trace_id == parent_ctx.trace_id


def test_export_generation_event_adds_event_to_current_span():
    tracer = trace.get_tracer("test")
    record = AuditRecord(
        timestamp=datetime(2026, 7, 24, 12, 0, 0, tzinfo=timezone.utc),
        backend="snapkv",
        budget=256,
        prompt_metadata={"task": "qa", "doc_length": 4096},
    )
    with tracer.start_as_current_span("caller-span"):
        export_generation_event(record)

    spans = _EXPORTER.get_finished_spans()
    assert len(spans) == 1
    events = spans[0].events
    assert len(events) == 1
    event = events[0]
    assert event.name == "kvcalib.generation"
    assert event.attributes["kvcalib.backend"] == "snapkv"
    assert event.attributes["kvcalib.budget"] == 256
    assert event.attributes["kvcalib.prompt.task"] == "qa"
    assert event.attributes["kvcalib.prompt.doc_length"] == 4096
    # Event timestamp should reflect the record's own timestamp, not "now".
    expected_ns = int(record.timestamp.timestamp() * 1e9)
    assert event.timestamp == expected_ns


def test_export_generation_event_is_a_noop_with_no_active_span():
    record = AuditRecord(backend="h2o", budget=128, prompt_metadata={})
    # No active span -- trace.get_current_span() returns a non-recording span;
    # this must not raise.
    export_generation_event(record)
    assert len(_EXPORTER.get_finished_spans()) == 0


def test_export_generation_event_stringifies_non_scalar_metadata():
    tracer = trace.get_tracer("test")
    record = AuditRecord(backend="h2o", budget=128, prompt_metadata={"tags": ["a", "b"]})
    with tracer.start_as_current_span("caller-span"):
        export_generation_event(record)

    event = _EXPORTER.get_finished_spans()[0].events[0]
    assert event.attributes["kvcalib.prompt.tags"] == "['a', 'b']"
