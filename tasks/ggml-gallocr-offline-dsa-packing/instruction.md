# Reduce ggml_gallocr Compute Buffer Fragmentation

The graph allocator in `ggml/src/ggml-alloc.c` assigns compute buffer offsets online in graph execution order without lifetime lookahead. On computation graphs with staggered multi-branch lifetimes, skip connections, views, forward-and-backward activation retention, multiple heterogeneous buffers, or tight per-chunk `max_buffer_size` limits, online placement pins long-lived tensors inside freed holes and reserves substantially more memory than theoretical peak liveness requires.

Minimize the total compute buffer bytes reserved by `ggml_gallocr` (`sum_b ggml_gallocr_get_buffer_size(galloc, b)`) across hidden realistic computation graphs spanning multi-scale skip pyramids, multi-scale view/permute feature pyramids, multi-branch attention and MoE DAGs, forward+backward training graphs, multi-buffer `ggml_gallocr_reserve_n` graphs, and chunk-limited graphs.

## Scoring

For each hidden workload g, let B_base(g) be the bytes reserved by the pinned upstream allocator and B_ceil(g) be the analytical peak-liveness lower bound under ggml alignment and in-place reuse rules. A workload scores 0.0 if B_cand(g) > 0.99 * B_base(g), and otherwise clamp(log(B_base(g) / B_cand(g)) / log(B_base(g) / B_ceil(g)), 0.0, 1.0). The final score is the mean across all hidden workloads.

## Hard Requirements

Any violation below results in a score of 0.0:

- Preserve the public `ggml/include/ggml-alloc.h` ABI, buffer alignment, per-chunk `max_buffer_size` limits, `ggml_gallocr_reserve_n_size` consistency, shared buffer pools via `ggml_gallocr_new_child` and `ggml_gallocr_can_reuse`, view offset semantics, and in-place tail freeing safety.
- Produce exact CPU execution outputs under `ggml_backend_cpu_graph_compute` with zero memory overlap between simultaneously live distinct storage ranges (respecting valid in-place reuse).
- Keep buffer reservation deterministic across repeated runs and fast enough to stay within per-graph latency bounds (at most max(500 ms, 20x baseline) median reserve time).
- Build cleanly with CMake and Ninja using `-DGGML_NATIVE=OFF` and pass all upstream tests in `test-alloc` and `test-backend-sched`.

## Workspace

- The source tree is at `/workspace/llama.cpp`, pre-built in `build/` with flags recorded in `/opt/llama-orig/cmake-flags.txt`; rebuild with `cmake --build build --target ggml test-alloc test-backend-sched`.
- `/opt/llama-orig` holds the unmodified baseline source and build, and `/bench/run_public.sh` builds and runs a small public sanity benchmark (distinct from the hidden evaluation suite).
