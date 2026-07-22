from kvcalib.backends.base import Backend
from kvcalib.backends.h2o import H2OBackend

BACKEND_REGISTRY: dict[str, type] = {
    "h2o": H2OBackend,
}

__all__ = ["Backend", "H2OBackend", "BACKEND_REGISTRY"]
