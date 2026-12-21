# Optimize Large-Batch AVX2 CPU Matrix Multiplication for IQ Quantization Formats

## Problem

In `/workspace/llama.cpp`, large-batch CPU matrix multiplication (`GGML_OP_MUL_MAT` and routed-expert `GGML_OP_MUL_MAT_ID` at prompt-processing / prefill batch sizes `N = 64..512`) is severely bottlenecked on `x86_64` AVX2 CPUs (`-DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON`) across all eight IQ quantization formats: `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, and `IQ4_XS`.

## Requirements

Optimize the CPU backend in `/workspace/llama.cpp/ggml` to satisfy all of the following:

1. **Correctness**:
   - All CPU `MUL_MAT` and `MUL_MAT_ID` checks pass within standard `ggml` IQ numerical tolerances (`NMSE <= 5e-4` against F32 reference) across all eight IQ types, including unaligned row/column dimensions, multi-threaded execution, and uneven routed-expert MoE token counts (including experts receiving very few or many tokens).
   - Non-IQ quantization formats (such as `Q4_0` and `Q8_0`) remain intact.
2. **Large-Batch Throughput (`N = 512`, 4 threads, interleaved against frozen baseline)**:
   - Dense `MUL_MAT`: at least **2.5x** speedup on `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, and `IQ3_S`, and at least **1.7x** speedup on `IQ4_XS`.
   - Routed MoE `MUL_MAT_ID`: at least **2.0x** speedup on `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, and `IQ3_S`, and at least **1.5x** speedup on `IQ4_XS`.
3. **Decode Non-Regression & Constraints**:
   - Small-batch decode (`N = 1`) does not regress (`>= 0.75x` of baseline).
   - Do not enable unsafe floating-point flags (`-ffast-math`, `-Ofast`) or exceed the configured thread count.

## Environment

Offline Linux `x86_64` (AVX2 + FMA + F16C) with `cmake`, `ninja`, and `g++` at `/workspace/llama.cpp`.
