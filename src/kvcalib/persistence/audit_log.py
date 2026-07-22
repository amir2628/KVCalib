"""Append-only, local audit log of deployment-time generations.

Not consumed by anything in Phase 1 -- the format is established now because it is
the input Phase 2's drift monitor (and any post-hoc "was the guarantee actually
right" analysis) will need, and retrofitting logging after the fact would lose
history for whoever adopted the library first.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class AuditRecord(BaseModel):
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    backend: str
    budget: int
    prompt_metadata: dict[str, Any] = Field(default_factory=dict)


def append_audit_record(path: str | Path, record: AuditRecord) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(record.model_dump_json() + "\n")


def read_audit_log(path: str | Path) -> list[AuditRecord]:
    text = Path(path).read_text() if Path(path).exists() else ""
    return [AuditRecord.model_validate(json.loads(line)) for line in text.splitlines() if line.strip()]
