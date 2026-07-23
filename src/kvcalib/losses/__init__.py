from kvcalib.losses.exact_match import ExactMatchLoss
from kvcalib.losses.metric_degradation import MetricDegradationLoss

LOSS_REGISTRY: dict[str, type] = {
    "exact_match": ExactMatchLoss,
    "metric_degradation": MetricDegradationLoss,
}

__all__ = ["ExactMatchLoss", "MetricDegradationLoss", "LOSS_REGISTRY"]
