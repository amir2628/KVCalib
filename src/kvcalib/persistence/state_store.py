"""Local, network-free persistence for `CalibrationResult`."""

from __future__ import annotations

import hashlib
from pathlib import Path

from kvcalib.core.result import CalibrationResult
from kvcalib.core.types import CalibrationPrompt


def hash_calibration_set(prompts: list[CalibrationPrompt]) -> str:
    """Stable hash of a calibration batch, for reproducibility checks on reload."""
    digest = hashlib.sha256()
    for p in prompts:
        digest.update(p.model_dump_json(exclude={"metadata"}).encode("utf-8"))
    return digest.hexdigest()


def save_state(result: CalibrationResult, path: str | Path) -> None:
    Path(path).write_text(result.model_dump_json(indent=2))


def load_state(path: str | Path) -> CalibrationResult:
    return CalibrationResult.model_validate_json(Path(path).read_text())
