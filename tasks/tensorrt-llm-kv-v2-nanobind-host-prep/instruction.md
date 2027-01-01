# Native C++20 Host Decode Metadata and Generation Admission for TensorRT-LLM

On CPU-bound decode iterations with large active batches, two host paths in `/workspace/TensorRT-LLM` add substantial per-step Python overhead: steady CSA2 page-table change detection in `tensorrt_llm/_torch/attention/backends/sparse/csa2/metadata.py` and leading generation prefix admission in `tensorrt_llm/_torch/pyexecutor/scheduler/scheduler_v2.py`.

Implement C++20 nanobind host accelerators for both paths so single-core pinned-CPU latency drops substantially while preserving exact functional, fallback, and scheduler-state parity.

## CSA2 Steady Decode Page-Change Detection

Expose a GIL-released C++20 function `decode_page_changes` under `cpp/tensorrt_llm/nanobind/csa2HostPrep/` on `tensorrt_llm.bindings.internal.csa2_host_prep` and export a Python wrapper `decode_page_changes` from `tensorrt_llm._torch.attention.backends.sparse.csa2.host_prep`.

The wrapper accepts contiguous CPU snapshots of starts, capacities, lengths, and storage versions for the current and previous steps, a row mapping (a slice for identity order or an int64 array with -1 marking newly joined requests), along with block size, sliding-window size, and max sequence length.

Return the boolean page-change mask on a steady step, False on an advance discontinuity where advance is negative or exceeds the query length, and None without mutating the output buffer on unsupported, unaligned, overlapping, out-of-bounds, or invalid inputs so callers fall back to NumPy.

Update `CSA2TrtllmMetadata._steady_generation_step` and `prepare_csa2` to consume the row map and moved mask in a single pass while falling back transparently whenever the native wrapper declines.

## KV Cache Manager V2 Generation Prefix Admission

Expose a C++20 function `schedule_generation_prefix` under `cpp/tensorrt_llm/nanobind/genHost/` on `tensorrt_llm.bindings.internal.gen_host`, wired into `cpp/tensorrt_llm/nanobind/CMakeLists.txt` and `cpp/tensorrt_llm/nanobind/bindings.cpp`.

Starting at start_index, admit consecutive generation-in-progress `LlmRequest` entries within request and token budgets (charging 1 plus draft token length per request via the allocate callback) and return the admitted count, admitted token total, and optional failed allocation token count so Python retains ownership of allocation failures, draft rollbacks, deferred-close flushes, tail evictions, and lost-KV recovery.

Add keyword-only `native_generation_admission` (defaulting to False) on `RuntimeHooks`, forward it through `create_py_executor_resources` in `tensorrt_llm/_torch/pyexecutor/_util.py` into `KVCacheV2Scheduler`, honor the `TLLM_V2_GEN_HOST_CPP` environment override (1 or 0), and restrict the fast path to eligible single-beam non-PEFT `KVCacheV2Scheduler` batches.

## Build and Verification

Rebuild the host nanobind extension after C++ edits via `/usr/local/bin/trtllm-build-host-nb --repo /workspace/TensorRT-LLM`.

Verification compiles your C++20 sources fresh from a read-only snapshot, checks parity across randomized workloads and edge cases, and scores pinned single-core speedup over the unmodified base implementation on a continuous 0.0 to 1.0 scale (0.0 on any correctness failure).
