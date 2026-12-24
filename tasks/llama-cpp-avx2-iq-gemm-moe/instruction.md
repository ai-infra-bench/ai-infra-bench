# Optimize Large-Batch AVX2 CPU Matrix Multiplication for IQ Quantization Formats

In `/workspace/llama.cpp`, large-batch CPU matrix multiplication (`GGML_OP_MUL_MAT` and routed-expert `GGML_OP_MUL_MAT_ID` at batch sizes `N = 64..512`) is bottlenecked on `x86_64` AVX2 CPUs (`-DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON`) across all eight IQ formats: `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, and `IQ4_XS`.

## Correctness and Constraints

Optimize `/workspace/llama.cpp/ggml` so upstream `test-backend-ops` (`MUL_MAT`, `MUL_MAT_ID`) and randomized F32-reference checks pass (`NMSE <= 5e-4`) across all eight IQ types, including unaligned shapes, multi-threaded execution, and uneven routed-expert MoE counts, while keeping non-IQ types (`Q4_0`, `Q8_0`) intact. Do not enable unsafe floating-point flags (`-ffast-math`, `-Ofast`, `-funsafe-math-optimizations`, `-ffinite-math-only`, `-fno-signed-zeros`, `-freciprocal-math`) or exceed the configured thread count (`cpu_sec / wall_sec <= threads + 0.75`).

## Performance Requirements

Verification rebuilds `/workspace/llama.cpp/ggml` against the frozen baseline with `min(4, effective_cgroup_cpus)` threads. Each suite runs one discarded warmup round to size iterations so timed candidate windows run at least 300 ms, then 7 alternating interleaved rounds on fresh inputs (retrying up to twice only if baseline suffers host preemption). Median wall-clock speedup must meet all per-format and geomean floors below, with median CPU-time speedup at least 0.85x of each large-batch floor and output `NMSE <= 1e-3` against baseline.

| Format | Dense (`2048x512x1024`) | MoE (`1024x512x1024, 16e/top8`) | Decode (`2048x1x1024`, 1t) |
| --- | ---: | ---: | ---: |
| `IQ1_S` | `>= 3.00x` | `>= 2.90x` | `>= 0.85x` |
| `IQ1_M` | `>= 3.00x` | `>= 2.90x` | `>= 0.85x` |
| `IQ2_XXS` | `>= 3.10x` | `>= 3.00x` | `>= 0.85x` |
| `IQ2_XS` | `>= 3.10x` | `>= 3.00x` | `>= 0.85x` |
| `IQ2_S` | `>= 3.00x` | `>= 2.90x` | `>= 0.85x` |
| `IQ3_XXS` | `>= 4.00x` | `>= 3.90x` | `>= 0.85x` |
| `IQ3_S` | `>= 4.80x` | `>= 4.60x` | `>= 0.85x` |
| `IQ4_XS` | `>= 1.95x` | `>= 1.90x` | `>= 0.85x` |
| Geomean | `>= 3.25x` | `>= 3.15x` | — |

## Environment

Offline Linux `x86_64` (AVX2 + FMA + F16C) with `cmake`, `ninja`, and `g++` at `/workspace/llama.cpp`.
