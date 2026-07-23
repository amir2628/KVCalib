"""Exceptions raised by the Phase 2 drift monitor (`kvcalib.monitor.aci`)."""

from __future__ import annotations


class GuaranteeInvalidatedError(Exception):
    """Raised once live traffic has drifted from the calibration distribution far
    enough that the calibrated budget's CRC guarantee (E[loss] <= alpha) can no
    longer be trusted.

    This is the online-monitoring counterpart to `MonotonicityViolationError`
    (`kvcalib.core.validation`): that one refuses to *produce* a guarantee from a
    bad calibration curve; this one flags that an already-produced guarantee has
    *stopped applying* to what's actually being served. Both exist so KVCalib fails
    loudly rather than silently continuing to certify a number that no longer holds
    -- see `docs/understanding_the_guarantee.md`.

    `state` carries the `DriftMonitorState` (step count, current ACI-tracked
    effective alpha, running mean of realized loss) at the moment of detection, for
    logging/telemetry without needing to re-parse the message string.
    """

    def __init__(self, message: str, state: object | None = None):
        super().__init__(message)
        self.state = state
