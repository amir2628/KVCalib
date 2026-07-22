# Monotonicity report: PyramidKV backend, exact-match loss, LongBench `multifieldqa_en`

**Status: could not validate.** Unlike the H2O and SnapKV reports, this is not a
pass/fail result on a complete loss curve -- real-model generation with `PyramidKVPress`
crashes for a subset of (prompt, budget) combinations across the standard grid, for a
reason specific to how it evicts tokens, not to `PyramidKVBackend`'s budget-to-ratio
translation. This report documents the failure, the root cause (confirmed by reading
`transformers`/`kvpress` source, not inferred), two concrete remediation paths that
were investigated and ruled out, and what's excluded from Phase 2 as a result.

## What happened

Running the standard 39-prompt x 7-budget `multifieldqa_en` matrix (same setup as the
H2O and SnapKV reports) crashed partway through:

```
RuntimeError: The size of tensor a (1621) must match the size of tensor b (1676)
at non-singleton dimension 3
```

raised inside `transformers`' `eager_attention_forward`, during the decode step (not
during prefill/compression), for one of the 39 x 7 combinations.

## Root cause (confirmed, not inferred)

`PyramidKVPress` overrides `compress()` to allocate a **different KV-cache length per
transformer layer** -- more budget to lower layers, less to higher ones (that is its
entire mechanism). H2O, SnapKV, and StreamingLLM all use `ScorerPress.compress()`
unmodified with a single scalar `compression_ratio`, so they always produce a
*uniform* cache length across every layer; that is why none of them hit this.

A minimal repro isolates exactly when this fires:

| budget | compression ratio | per-layer cache length | result |
|---|---|---|---|
| 32   | 0.953 | uniform (32 at every layer) | OK |
| 64   | 0.906 | uniform (64 at every layer) | OK |
| 128  | 0.812 | uniform (128 at every layer) | OK |
| 256  | 0.624 | uniform (256 at every layer) | OK |
| **512** | **0.247** | **varies 408-616 across 24 layers** | **CRASH** |
| 1024 | 0.000 (no eviction) | uniform (full context at every layer) | OK |

`PyramidKVPress.get_layer_budget()` has its own guard that falls back to a uniform
per-layer budget when its pyramid math would produce an invalid range; at this
model's layer count/window_size/beta, that guard happens to trigger at very
aggressive or zero compression, but not at moderate compression -- so whether a given
(document length, budget) pair crashes is a property of the pyramid arithmetic, not
something predictable or avoidable by choosing "safer" budgets across a real grid
where every document has a different length (and therefore a different
compression_ratio per budget).

Reading `transformers` 5.2.0's own source confirms *why* uniform-length passes and
non-uniform fails, precisely:

- `Qwen2Model.forward()` calls `past_key_values.get_seq_length()` **once**, with no
  `layer_idx` argument (defaulting to layer 0), and builds **one** causal mask via
  `create_causal_mask()` **before** the per-layer loop. The same mask object is then
  reused, unchanged, for every layer's attention call.
- This is only correct when every layer's actual cache length matches what that one
  mask was built for -- true for H2O/SnapKV/StreamingLLM, false by design for
  PyramidKV.
- `masking_utils.ALL_MASK_ATTENTION_FUNCTIONS` registers a mask-builder per
  `attn_implementation`: `sdpa_mask`, `eager_mask`, and `flex_attention_mask` **all**
  build a concrete, fixed-`kv_length` mask (a dense tensor for sdpa/eager, a
  `BlockMask` for flex_attention) via this same single-call-before-the-loop path.
  Only `flash_attention_mask` (registered for `flash_attention_2`/`flash_attention_3`)
  is special-cased to return `None` for the unpadded case, deferring entirely to
  per-call implicit causal masking inside the flash kernel itself -- which is what
  lets it tolerate each layer receiving a differently-shaped key/value tensor.
- `transformers.utils.is_flash_attn_2_available()` (and the `_3` variant) explicitly
  requires `is_torch_cuda_available() or is_torch_mlu_available()` before even
  checking whether a `flash_attn`-named package is importable -- there is no MPS
  branch in this code at all. This gate is on physical accelerator type, not on
  whether a working fused-attention kernel is present.

Net effect: in this version of `transformers`, per-layer variable-length KV caches
are only supported under `flash_attention_2`/`flash_attention_3`, and those are
hard-gated to CUDA/HIP/Cambricon-MLU hardware. This is an upstream architectural
constraint in `transformers`' mask-construction code, not a bug in `kvpress`'s
`PyramidKVPress`, and not a bug in `PyramidKVBackend`'s budget-to-ratio translation
(confirmed separately: `PyramidKVBackend.apply()` always returns a correctly
parameterized press; the crash is entirely downstream, inside `kvpress`'s
generation pipeline, triggered by an interaction between two libraries neither of
which this project modifies).

## Two remediation paths investigated on this hardware, both ruled out

**FlexAttention (PyTorch 2.13's native MPS support)**: loads and is accepted as a
valid `attn_implementation` for Qwen2 (`model.config._attn_implementation ==
"flex_attention"` after loading). However:
1. Empirically, even a *baseline* H2O generation (no PyramidKV involved) fails
   immediately with `TypeError: flex_attention_forward() got multiple values for
   argument 'scaling'` in this transformers version -- an unrelated bug, not the
   masking issue being investigated.
2. Independent of (1): `flex_attention_mask()`'s own source (quoted above) builds a
   `BlockMask` with a single fixed `KV_LEN`, via the identical
   single-call-before-the-layer-loop path as `sdpa_mask`/`eager_mask`. Even with (1)
   fixed, this would not avoid the per-layer mismatch -- it is not a "flash-style"
   no-shared-mask implementation, just a different (compiled) kernel for evaluating
   the same shared mask.

**`mps-flash-attn` (PyPI, 0.6.1, MIT)**: exists, is real and actively maintained, and
does target Apple Silicon flash attention specifically. Investigated concretely
rather than assumed incompatible:
1. `pip install --dry-run mps-flash-attn` against this project's environment
   resolves to **downgrading torch from 2.13.0 to 2.11.0** (`mps-flash-attn`
   declares `torch>=2.5,<2.12`) -- a real, confirmed conflict with the version
   this project already pins and every other backend is validated against, not a
   hypothetical one.
2. Independent of (1): per its GitHub README, `mps-flash-attn` integrates by
   patching `torch.nn.functional.scaled_dot_product_attention` itself -- i.e. it
   replaces the *kernel* invoked by `attn_implementation="sdpa"`. It does not touch
   or bypass `transformers`' mask-construction step. The same fixed-`kv_length`
   mask described above would still be built by `sdpa_mask()` and handed to
   whatever kernel computes the attention, patched or not -- the mismatch happens
   before the kernel is ever called.

Both paths were ruled out for concrete, source-level and dependency-level reasons,
not because they "seemed unlikely" -- and both would fail independently of each
other's specific issue, since the root cause (a mask built once, outside the
per-layer loop, assuming uniform cache length) is orthogonal to which kernel
ultimately consumes that mask.

## Conclusion

PyramidKV/exact-match/`multifieldqa_en` cannot be validated end-to-end on this
hardware and software stack. `PyramidKVBackend` is left as implemented (its
budget-to-ratio translation is correct and not the source of this issue) but is
**excluded from Phase 2's repeat-split coverage validation and cross-backend
comparison** until either `transformers` gains a non-CUDA-gated no-shared-mask
attention path, or this is run on CUDA/HIP/MLU hardware where
`flash_attention_2`/`_3` is actually available. See `KVCALIB_PROJECT_SPEC.md` and
the README for the corresponding note.
