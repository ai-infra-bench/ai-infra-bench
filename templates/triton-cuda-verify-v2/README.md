# Triton / CUDA Kernel Verify v2 Template (`triton-cuda-verify-v2`)

Canonical gold verifier template for Triton (`@triton.jit`) and CUDA kernel
optimization tasks (fused attention, quantized GEMM, MoE routing/permutation,
reductions, and HBM-bandwidth or Tensor-Core-bound device kernels).

## Kernel Verification Invariants

1. **Real device execution only**: verifies `torch.cuda.is_available()`, executes
   the candidate kernel across randomized shapes including non-power-of-two and
   misaligned edge dimensions, and never substitutes AST inspection or mocked
   `torch.cuda` / `triton` stubs for execution.
2. **Isolated JIT cache**: points `TRITON_CACHE_DIR` and `TORCHINDUCTOR_CACHE_DIR`
   to the worker's private scratch directory so the unprivileged UID `65534`
   worker compiles fresh kernels from the read-only candidate snapshot without
   reading pre-poisoned cache entries from `/workspace`.
3. **L2 cache flush + device event + parent wall-clock corroboration**: flushes
   GPU L2 cache between timed rounds, records `torch.cuda.Event` elapsed kernel
   time alongside parent-owned `time.perf_counter()` round-trip timing, and
   brackets the run with `measure_with_drift_gate` and `ParentNvmlProfiler`.
4. **High-precision reference hard gate**: validates candidate kernel outputs
   against a high-precision FP32/FP64 reference in the trusted parent (or via
   parent-verified sample + SHA-256 commitment across randomized inputs) and
   checks output tensor non-aliasing and finiteness (`NaN`/`Inf` -> `0.0`).
5. **Hardware-anchored coupled roofline**: scores achieved HBM bandwidth or
   TFLOPS via `HardwareAnchor` + `roofline_linear` / `roofline_log_bounded`
   (with anti-double-concave guard `gamma >= 1.0`) coupled with peak VRAM delta
   via `coupled_min_floor_score`.
