import pytest

from kvcalib.backends import (
    BACKEND_REGISTRY,
    H2OBackend,
    PyramidKVBackend,
    SnapKVBackend,
    StreamingLLMBackend,
)

ALL_BACKENDS = [H2OBackend(), SnapKVBackend(), PyramidKVBackend(), StreamingLLMBackend()]


@pytest.mark.parametrize("backend", ALL_BACKENDS, ids=lambda b: b.name)
def test_budget_at_or_above_context_length_is_a_no_op(backend):
    press = backend.apply(model=None, budget=1000, context_length=1000)
    assert press.compression_ratio == 0.0
    press = backend.apply(model=None, budget=2000, context_length=1000)
    assert press.compression_ratio == 0.0


@pytest.mark.parametrize("backend", ALL_BACKENDS, ids=lambda b: b.name)
def test_budget_below_context_length_computes_matching_ratio(backend):
    press = backend.apply(model=None, budget=250, context_length=1000)
    assert press.compression_ratio == pytest.approx(0.75)


@pytest.mark.parametrize("backend", ALL_BACKENDS, ids=lambda b: b.name)
def test_ratio_is_always_in_valid_kvpress_range(backend):
    # ScorerPress.__post_init__ requires 0 <= compression_ratio < 1.
    for budget, context_length in [(1, 4096), (2048, 4096), (4095, 4096), (4096, 4096)]:
        press = backend.apply(model=None, budget=budget, context_length=context_length)
        assert 0.0 <= press.compression_ratio < 1.0


def test_backend_registry_contains_all_four():
    assert set(BACKEND_REGISTRY) == {"h2o", "snapkv", "pyramidkv", "streamingllm"}
    for name, cls in BACKEND_REGISTRY.items():
        assert cls().name == name


def test_snapkv_and_pyramidkv_window_size_is_valid_for_short_contexts():
    # window_size must stay below context_length even for very short prompts, since
    # SnapKVPress.score() asserts query length > window_size.
    for backend in [SnapKVBackend(), PyramidKVBackend()]:
        press = backend.apply(model=None, budget=2, context_length=8)
        assert press.window_size < 8
