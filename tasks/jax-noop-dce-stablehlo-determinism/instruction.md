# Fix Trace-History-Dependent StableHLO Lowering in No-Op Dead-Code Elimination

## Problem

Lowering a `jax.jit`-compiled function to StableHLO (`jax.jit(f).lower(...).as_text()`) can produce different StableHLO text depending on what the process traced or lowered earlier.

When a program invokes nested `jax.jit` subcomputations across multiple call sites—for example, reusing an inner `jit` subcomputation both through an outer call that uses all outputs and through a call that discards an output—MLIR lowering deduplicates repeated subcomputations by `Jaxpr` object identity. Today, dead-code elimination (DCE) constructs a new `Jaxpr` copy even when it eliminates nothing. As a result, `Jaxpr` object identity across repeated subcomputations depends on whether layered internal DCE caches happen to stay warm or have inner entries evicted by unrelated tracing. When an outer DCE cache entry outlives evicted inner entries, lowering can observe two structurally identical but distinct `Jaxpr` objects for the same unchanged subcomputation and emit duplicate StableHLO functions (`func.func`), differing from a fresh lowering after `jax.clear_caches()`.

## Requirements

1. **Trace-history-independent StableHLO lowering for unchanged subcomputations**:
   For programs whose repeated subcomputations are left unchanged by DCE, `jax.jit(f).lower(...).as_text()` must emit identical StableHLO regardless of prior tracing/lowering history or partial eviction of internal DCE caches, matching a fresh lowering after `jax.clear_caches()`.

2. **Identity preservation on no-op DCE**:
   When `jax.interpreters.partial_eval.dce_jaxpr(jaxpr, used_outputs, instantiate=...)` eliminates nothing—all outputs are used, all inputs are used, and every equation in the `Jaxpr` is unchanged—it must return the exact input `Jaxpr` object (`new_jaxpr is jaxpr`) rather than allocating an equal copy.

3. **Preserve real DCE pruning and execution semantics**:
   When any output is unused, any input is unused (and not forced by `instantiate`), or any equation (including nested `jit`, control-flow, or closed-call subcomputations) is eliminated or rewritten by DCE, DCE must continue to prune dead outputs, dead inputs, and dead or rewritten equations accurately and preserve numerical results of lowered/compiled functions.

4. **No weak-reference cache pinning / memory leaks**:
   Preserving `Jaxpr` identity on no-op DCE must not cause weak-reference-keyed DCE caches (including the core `partial_eval` DCE cache, the `jit`/`pjit` DCE cache, and closed-call DCE caches) to retain strong references to their key `Jaxpr` objects. Once callers drop references to a `Jaxpr` (or a `jit`-compiled function closing over device arrays) and garbage collection runs, the `Jaxpr` and any closed-over buffers must be collectable rather than pinned indefinitely in cache.

## Scope

This fix targets subcomputations that DCE leaves unchanged. Subcomputations that DCE genuinely rewrites (for instance, dropping an output or pruning an internal equation) do not have an original unchanged `Jaxpr` object to anchor identity to, so content-hashed lowering deduplication or cross-cache coherent eviction for rewritten subcomputations is out of scope.
