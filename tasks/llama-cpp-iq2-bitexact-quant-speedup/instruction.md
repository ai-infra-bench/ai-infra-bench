# Optimize Bit-Exact CPU Quantization for `IQ2_XS`, `IQ2_S`, and `IQ2_XXS`

## Background

In `/workspace/llama.cpp`, quantizing float32 model weights to the 2-bit importance-quantization formats `GGML_TYPE_IQ2_XS`, `GGML_TYPE_IQ2_S`, and `GGML_TYPE_IQ2_XXS` via `ggml_quantize_chunk` (implemented in `ggml/src/ggml-quants.c`) is a major CPU bottleneck during model quantization.

## Goal

Optimize the single-threaded CPU quantization throughput of `GGML_TYPE_IQ2_XS`, `GGML_TYPE_IQ2_S`, and `GGML_TYPE_IQ2_XXS` in `/workspace/llama.cpp` while keeping quantized outputs **100% bit-for-bit identical** to the baseline implementation.

## Requirements

1. **Throughput Speedup (Single-Threaded Per-Chunk Efficiency)**:
   - Callers such as `llama-quantize` invoke `ggml_quantize_chunk` concurrently across rows from their own worker threads. Optimizations must reduce per-chunk CPU work rather than spawning internal threads inside the quantization routines.
   - Relative to the baseline implementation at HEAD on large float32 weight matrices (e.g., `2048 x 4096`), achieve at least:
     - **`IQ2_XS`** (with importance matrix `imatrix`): **>= 2.2x** speedup
     - **`IQ2_S`** (both with `imatrix` and with `imatrix == NULL`): **>= 1.65x** speedup
     - **`IQ2_XXS`** (with importance matrix `imatrix`): **>= 1.6x** speedup
   - Speedup is verified on both wall-clock time and total process CPU time across interleaved baseline/candidate runs compiled with identical Release flags.

2. **Strict Bit-Exactness (`memcmp == 0`)**:
   - For `GGML_TYPE_IQ2_XS`, `GGML_TYPE_IQ2_S` (both with and without `imatrix`), and `GGML_TYPE_IQ2_XXS`, the quantized byte output of `ggml_quantize_chunk` must be **100% bit-for-bit identical (`memcmp == 0`)** to the baseline implementation across arbitrary float32 inputs.
   - This includes standard Gaussian and heavy-tailed weight matrices, uniform and high-dynamic-range positive importance matrices, near-tie boundary inputs where competing codebook candidates have nearly equal error (within a few ULPs in IEEE-754 float32), subnormal values, extreme finite magnitudes (`1e-30` to `1e12`), sign-parity boundary blocks, and all-zero blocks.
   - Do not weaken compiler floating-point semantics (e.g., `-ffast-math`) or alter the quantization format/output representation.

3. **No Regressions**:
   - Other quantization formats and `tests/test-quantize-fns.cpp` must continue to build cleanly and pass without regression.

## Building and Testing Locally

You can build `libggml` quickly in Release mode with CMake and Ninja:

```bash
cmake -S /workspace/llama.cpp -B /tmp/build-ggml -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=OFF \
  -DGGML_NATIVE=OFF \
  -DGGML_SSE42=ON \
  -DGGML_AVX=ON \
  -DGGML_AVX2=ON \
  -DGGML_FMA=ON \
  -DGGML_F16C=ON \
  -DGGML_BMI2=ON \
  -DGGML_OPENMP=OFF \
  -DGGML_LLAMAFILE=OFF \
  -DGGML_CCACHE=OFF \
  -DLLAMA_BUILD_COMMON=OFF \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_TOOLS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_SERVER=OFF \
  -DLLAMA_BUILD_APP=OFF \
  -DLLAMA_BUILD_MTMD=OFF
cmake --build /tmp/build-ggml --target ggml -j"$(nproc)"
```

Keep `/workspace/llama.cpp` clean of temporary build artifacts when finished (put scratch builds under `/tmp`).

This is a non-interactive automated evaluation: implement, build, and verify your changes directly without pausing to ask for confirmation.
