# Implement High-Throughput x86 Low-Bit Universal and LUT Quantized Linear Kernels

## Problem Statement

In TorchAO's standalone C++20 CPU linear stack (`torchao/csrc/cpu/torch_free_kernels/fallback/linear/channelwise_8bit_activation_groupwise_lowbit_weight.h` and `torchao/csrc/cpu/shared_kernels/linear_8bit_act_xbit_weight/kernel_selector.h`), `linear_8bit_act_xbit_weight` currently runs only on ARM NEON targets. On x86_64 hosts, the fallback activation-packing and matmul entry points throw at runtime, and the LUT packed weight format has no non-ARM registration or format selection, preventing x86_64 packing and execution of quantized models exported for ExecuTorch.

## Objective

Implement complete, high-throughput x86_64 C++20 support for channelwise 8-bit activation, groupwise low-bit weight linear execution in universal (1–8-bit) and LUT (1–4-bit) modes while preserving exact packed bit-layout interoperability with the `nr=8, kr=16, sr=2` ARM NEON format.

## Requirements and Invariants

- **Activation packing:** Implement `packed_activations_size`, `packed_activations_offset`, and `pack_activations` using per-row asymmetric int8 quantization with round-half-to-even (`FE_TONEAREST`) and degenerate constant-row range widening to include zero. Match the ARM `mr=1` layout: float scale, int8 zero point, k int8 quantized values, plus per-group int32 sums when weight zeros are enabled.
- **Universal 1–8-bit matmul:** Implement `kernel_1x8x16_f32_fallback` for 1–8-bit weights packed by `torchao::weight_packing::pack_weights` (nr=8, kr=16, sr=2). Unpack signed low-bit weights (`idx - (1 << (nbit - 1))` for nbit < 8, signed int8 for nbit == 8), compute per-group integer dot products with activation/weight zero-point corrections, apply optional bias and clamping, and handle arbitrary output row strides and non-multiple M, N, and K tails without out-of-bounds writes.
- **LUT 1–4-bit packing and matmul:** Implement `packed_weights_with_lut_size`, `packed_weights_with_lut_offset`, and `pack_weights_with_lut` matching the ARM LUT byte layout (16-byte LUT per 8 columns, then per-group interleaved bitpacked indices, scales, mapped sums, optional zeros, and optional bias) for arbitrary signed int8 LUT entries and `n_luts >= 1`, plus `has_lut=true` in the fallback kernel.
- **Selector and prefill tiling:** Update `kernel_selector.h` on non-ARM targets so universal and LUT formats register decode and multi-row prefill linear configs, `select_packed_weights_with_lut_format` succeeds on x86_64 without weight zeros, and requesting weight zeros with the LUT format throws `std::runtime_error`.
- **Standalone C++20 build and performance:** Headers must compile cleanly with C++20 `-O3 -mavx2 -mfma` alongside `linear_8bit_act_xbit_weight.cpp` under `-DTORCHAO_PARALLEL_SINGLE_THREADED` and `libcpuinfo`. Scoring uses a continuous roofline over single-threaded decode (M=1) and prefill (M=16..128) throughput once all numerical and byte-layout checks pass; tile reuse across rows, cache blocking, and x86 SIMD (AVX2) vectorization are encouraged.
