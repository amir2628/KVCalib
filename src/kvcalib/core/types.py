"""Input data model for calibration."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class CalibrationPrompt(BaseModel):
    """One prompt in a calibration (or recalibration) batch.

    `reference_answer` is required for exact-match and other metric-degradation
    losses, since those measure accuracy against ground truth, not against the
    model's own unconstrained output. `metadata` is unused in Phase 1 and carried
    through for Phase 3's group-conditional coverage (task category, context-length
    bucket, etc.).
    """

    prompt: str
    reference_answer: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
