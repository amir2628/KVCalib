from kvcalib.backends.base import Backend
from kvcalib.backends.h2o import H2OBackend
from kvcalib.backends.pyramidkv import PyramidKVBackend
from kvcalib.backends.snapkv import SnapKVBackend
from kvcalib.backends.streamingllm import StreamingLLMBackend

BACKEND_REGISTRY: dict[str, type] = {
    "h2o": H2OBackend,
    "snapkv": SnapKVBackend,
    "pyramidkv": PyramidKVBackend,
    "streamingllm": StreamingLLMBackend,
}

__all__ = [
    "Backend",
    "H2OBackend",
    "SnapKVBackend",
    "PyramidKVBackend",
    "StreamingLLMBackend",
    "BACKEND_REGISTRY",
]
