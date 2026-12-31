# Coupled Memory-Plan Scheduling and Pool Packing in PyTorch Inductor

## Goal

Reduce static intermediate memory pool bytes produced by PyTorch Inductor (`torch==2.16.0+cpu`, commit `27e20e8715c941909a0fabc8d9efb408936a04b1`) when compiling `nn.Module` graphs on CPU with `memory_planning=True`, `memory_pool="intermediates"`, and `reorder_for_peak_memory=True`.

The checkout lives at `/workspace/pytorch`, and the installed `torch/_inductor` links directly to `/workspace/pytorch/torch/_inductor`, so edits take effect immediately on `import torch`.

## Problem

On multi-branch neural network graphs with heterogeneous tensor sizes, skip connections, shared ancestors, and dynamic batch dimensions, static intermediate pool usage depends on the coupling between execution ordering (`torch/_inductor/memory.py`, `reorder_for_peak_memory`) and static pool allocation (`torch/_inductor/codegen/memory_planning.py`, `MemoryPlanner`). Execution order determines the 2D live-interval geometry seen by the allocator, while alignment, fragmentation, and symbolic sizing govern which schedules achieve the smallest actual pool bytes.

## Evaluation Contract

Your changes in `/workspace/pytorch` are evaluated offline on a hidden suite of real PyTorch `nn.Module` graphs (static multi-branch, skip, and attention graphs plus a dynamic-shape graph marked with `mark_dynamic` and tested across unseen batch sizes), each compiled end-to-end with real CPU `torch.compile(..., backend="inductor")`.

For each workload $g$, the verifier extracts total static intermediate bytes $B_{\text{cand}}(g)$ directly from the generated `call()` wrapper (all pools holding any non-output buffer plus any unpooled direct intermediate allocations) and scores it against pristine baseline $B_{\text{base}}(g)$ and a provable analytical lower bound $B_{\text{ceil}}(g)$:

$$\text{score}(g) = \operatorname{clip}\!\left(\frac{B_{\text{base}}(g) - B_{\text{cand}}(g)}{B_{\text{base}}(g) - B_{\text{ceil}}(g)},\; 0.0,\; 1.0\right)$$

The final reward in `[0.0, 1.0]` is the arithmetic mean across hidden workloads. Unpatched baseline scores `0.0`.

## Hard Gates

Any failure yields reward `0.0`:

- Both `reorder_for_peak_memory` and `MemoryPlanner.plan` must run; node ordering must be an exact permutation respecting all DAG dependencies (and collective order when requested).
- The generated `call()` wrapper must have zero co-live byte-interval overlaps inside any pool (including aliases and reuses), 64-byte offset alignment, strict `[0, pool_size]` bounds, symbolic safety across unseen batch sizes (including `1` and prime sizes), no extra unpooled intermediate escapes, intact output volume, and $B_{\text{cand}}(g) \ge B_{\text{ceil}}(g)$.
- Outputs must match eager PyTorch (`rtol=1e-4, atol=1e-4`) across multiple random seeds and dynamic batch sizes, and regression checks (forward+backward gradients, in-place mutation/views, multi-output ops, zero-size tensors, all `memory_pool` modes, dynamic prime shapes) must pass.
- Total `(reorder_for_peak_memory + MemoryPlanner.plan)` compile time must stay within `max(1200 ms, 10.0 * baseline_time)`, and repeated compilations must produce bit-identical $B_{\text{cand}}(g)$.

## Public Sanity Check

A lightweight sanity harness (distinct from the hidden suite) is available at `/bench/run_public.sh`.
