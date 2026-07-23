"""OpenTelemetry export for calibration and deployment-time decision events.

Reuses OpenTelemetry's GenAI semantic conventions where they genuinely fit and
defines a project-specific `kvcalib.*` attribute namespace everywhere else --
there is no existing convention for an eviction budget, a calibrated risk target,
a corrected/measured risk value, a finite-sample guarantee string, or
group-conditional results (checked against
`open-telemetry/semantic-conventions-genai`'s spans/events/attribute-registry
docs before writing this module; `gen_ai.usage.cache_*` looked promising but is
specifically about provider-managed *prompt* caching, a different mechanism from
KV-cache eviction, so it is not reused here).

Both functions are opt-in and caller-driven, exactly like
`persistence.audit_log.append_audit_record` already is -- neither is wired
automatically into `Calibrator`, so using this module requires no change to
`Calibrator`'s public API or behavior. If the host application has not configured
an OpenTelemetry SDK/exporter, every call here is a documented no-op (this module
only calls `opentelemetry-api`; configuring an actual exporter and endpoint is the
host application's responsibility, not this project's -- see the project brief's
"do not build a competing dashboard").
"""

from __future__ import annotations

from typing import Any

from opentelemetry import trace

from kvcalib.core.result import CalibrationResult
from kvcalib.persistence.audit_log import AuditRecord

_TRACER_NAME = "kvcalib"


def _flatten_metadata(metadata: dict[str, Any], prefix: str) -> dict[str, Any]:
    """OTel attributes must be scalars (or homogeneous arrays of scalars); any
    metadata value that isn't already one of those is stringified rather than
    dropped, so nothing silently disappears from the exported event."""
    attributes: dict[str, Any] = {}
    for key, value in metadata.items():
        attributes[f"{prefix}.{key}"] = value if isinstance(value, (str, int, float, bool)) else str(value)
    return attributes


def export_calibration_span(result: CalibrationResult) -> None:
    """Emit a `kvcalib.calibrate` span for one `.fit()`/`.recalibrate()` result.

    Call this yourself right after `Calibrator.fit()`/`.recalibrate()` returns --
    it is not called automatically. `result.guarantee` is recorded in full as a
    span attribute; some trace backends truncate long string attributes, which is
    a backend limitation to be aware of, not something this module works around.

    If `result.group_results` is present (a group-conditional
    `MondrianRiskControl` result), one child span `kvcalib.group_result` is
    emitted per group rather than trying to encode a variable-cardinality dict as
    span attributes, which OTel attributes cannot represent directly (they must be
    scalars or flat arrays of scalars).
    """
    tracer = trace.get_tracer(_TRACER_NAME)
    with tracer.start_as_current_span("kvcalib.calibrate") as span:
        span.set_attributes(
            {
                "kvcalib.backend": result.backend,
                "kvcalib.loss_fn": result.loss_fn,
                "kvcalib.alpha": result.alpha,
                "kvcalib.n_calibration": result.n_calibration,
                "kvcalib.calibrated_budget": result.calibrated_budget,
                "kvcalib.fell_back_to_max_budget": result.fell_back_to_max_budget,
                "kvcalib.calibration_set_hash": result.calibration_set_hash,
                "kvcalib.guarantee": result.guarantee,
            }
        )
        if result.group_results:
            for group_result in result.group_results.values():
                with tracer.start_as_current_span("kvcalib.group_result") as group_span:
                    group_span.set_attributes(
                        {
                            "kvcalib.group": group_result.group,
                            "kvcalib.group.n": group_result.n_group,
                            "kvcalib.group.calibrated_budget": group_result.calibrated_budget,
                            "kvcalib.group.fell_back_to_global": group_result.fell_back_to_global,
                            "kvcalib.group.guarantee": group_result.guarantee,
                        }
                    )


def export_generation_event(record: AuditRecord) -> None:
    """Record one deployment-time generation decision as a `kvcalib.generation`
    *event* on the current span, not a new span of its own.

    Call this yourself alongside `persistence.audit_log.append_audit_record` --
    it is not called automatically.

    Why an event and not a span: a single audit-log record is a fact logged at a
    point in time, not an operation KVCalib is timing, so it does not need its own
    duration or place in the trace the way `kvcalib.calibrate` does. OTel's
    dedicated standalone Events/Logs API (`opentelemetry._logs`) is the "correct"
    long-term home for exactly this kind of record, per how GenAI's own
    `gen_ai.evaluation.result` is modeled -- but as of `opentelemetry-api` 1.44.0
    that API lives under a leading-underscore module, OTel's own convention for
    "not yet a stable public API," so this project does not depend on it yet.
    Instead this uses `Span.add_event()`, which is stable, existing Tracing API
    (not experimental) and is a correct, if older, way to represent a timestamped
    point-in-time fact attached to an ongoing operation.

    Trade-off worth stating plainly: a span event is only visible in the context
    of whatever span it's attached to -- weaker independent querying in some
    trace backends than a standalone log/event record would have. If a future
    version of this project needs generation-level events to be independently
    queryable outside of a parent span's context, the Logs-based Events API
    (once it stabilizes) is the thing to revisit then -- this is a known,
    accepted trade-off of the current OTel API surface, not a design flaw to fix
    now.

    If there is no ambient span (no OTel SDK configured, or called outside any
    span context), `trace.get_current_span()` returns a non-recording span and
    `add_event()` on it is a documented no-op -- the same zero-cost-when-untraced
    behavior as `export_calibration_span`. The local JSONL audit log
    (`append_audit_record`) is the durable record either way; this is purely an
    optional enrichment layer on top of it.
    """
    attributes: dict[str, Any] = {
        "kvcalib.backend": record.backend,
        "kvcalib.budget": record.budget,
    }
    attributes.update(_flatten_metadata(record.prompt_metadata, prefix="kvcalib.prompt"))
    timestamp_ns = int(record.timestamp.timestamp() * 1e9)
    trace.get_current_span().add_event("kvcalib.generation", attributes=attributes, timestamp=timestamp_ns)
