from kvcalib.losses.exact_match import ExactMatchLoss

LOSS_REGISTRY: dict[str, type] = {
    "exact_match": ExactMatchLoss,
}

__all__ = ["ExactMatchLoss", "LOSS_REGISTRY"]
