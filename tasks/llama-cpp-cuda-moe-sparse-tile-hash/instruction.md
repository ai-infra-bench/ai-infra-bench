# Optimize CUDA MUL_MAT_ID for Sparse High-Expert-Count MoE Routing

In `/workspace/llama.cpp`, Mixture-of-Experts models backed by a large expert bank expose thousands to tens of thousands of expert slots as `src0->ne[2]` (`n_experts`) to `GGML_OP_MUL_MAT_ID`, even during batched decode (9 to 32 tokens) or short prefill where active routed entries (`n_tokens * n_expert_used`) number only a few dozen to a few hundred.

On the current CUDA backend (`ggml/src/ggml-cuda`), this sparse high-expert regime hits two severe scaling bottlenecks:

- **Shared-memory cliff in few-row quantized multiplication**: The few-row MMQ `MUL_MAT_ID` quantizer allocates shared memory proportional to `n_experts`. Above 6,143 experts this exceeds the 48 KiB default shared-memory limit, disabling the few-row path in `ggml_cuda_should_use_mmq_few` and forcing fallback to full MMQ. Below 6,143 experts, large `n_experts`-proportional shared-memory allocations still hurt occupancy and scan thousands of inactive slots.
- **Inactive-expert overhead in MMQ and MMF scheduling**: Both `ggml_cuda_mul_mat_q` and `ggml_cuda_mul_mat_f` scale tile records and launches with `n_experts` via `mm_ids_helper`. When `n_experts` greatly exceeds active routed entries, almost all scheduled slots are empty, causing severe launch, memory, and load-imbalance overhead.

## Requirements

Optimize `GGML_OP_MUL_MAT_ID` inside `/workspace/llama.cpp/ggml/src/ggml-cuda/` (edits outside `ggml/src/ggml-cuda/` are ignored during evaluation):

- **Bounded-shared-memory sparse routing for few-row MMQ**: Remove the `n_experts`-proportional shared-memory bottleneck so few-row quantized `MUL_MAT_ID` remains active across large expert banks (well beyond 6,143 slots, up to at least 65,536 experts) while keeping per-block total shared memory (static plus dynamic) for routing and quantization kernels at or below 12 KiB whenever `nentries <= 1024`, independent of `n_experts`, with a safe fallback when `nentries > 1024`. Correctly handle repeated expert IDs within the same token, skipped slots (negative expert IDs) with zeroed destination rows, and bounded workspace sizing.
- **Active-entry scaling for MMQ and MMF**: When `n_experts` greatly exceeds active routed entries, ensure MMQ and MMF scheduling, launch grids, and Stream-K work distribution scale with active routed entries rather than total `n_experts`.
- **Numerical parity, VRAM discipline, and dense non-regression**: Match CPU references across quantized (`Q4_K`, `Q8_0`, `Q4_0`) and floating-point (`F16`, `BF16`) weights, broadcast (`ne11 == 1`) and non-broadcast activations, duplicate IDs, skipped/all-skipped slots, and dense small-expert workloads (64 to 256 experts) without regressing dense latency or inflating peak GPU memory.

## Build and Verification

An offline build tree is preconfigured in `/workspace/llama.cpp/build`:

```bash
cmake --build /workspace/llama.cpp/build --target test-backend-ops -j 8
/workspace/llama.cpp/build/bin/test-backend-ops test -b CUDA0 -o MUL_MAT_ID
```

Evaluation cleanly recompiles modified files under `ggml/src/ggml-cuda/` against frozen base libraries, auditing compiled objects against runtime/libc/CUDA-driver symbol interposition, custom constructor hooks, or filesystem/process I/O calls, and enforcing correctness, shared-memory bounds, VRAM bounds, and dense non-regression as hard gates before scoring sparse high-expert latency continuously toward the physical hardware roofline.
