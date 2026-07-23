"""KVCalib: calibrated, distribution-free budgets for KV-cache eviction.

Public API: `Calibrator`, `CalibrationPrompt`, `CalibrationResult`.
"""

from kvcalib.core.calibrator import Calibrator
from kvcalib.core.result import CalibrationResult, RiskCurvePoint
from kvcalib.core.types import CalibrationPrompt
from kvcalib.core.validation import InsufficientCalibrationDataError, MonotonicityViolationError

__version__ = "0.4.0"

__all__ = [
    "Calibrator",
    "CalibrationPrompt",
    "CalibrationResult",
    "RiskCurvePoint",
    "InsufficientCalibrationDataError",
    "MonotonicityViolationError",
]
