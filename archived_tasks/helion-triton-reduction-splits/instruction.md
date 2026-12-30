# Add `reduction_splits` to Helion's Triton Backend

In `/workspace/helion`, long reductions with few rows on ROCm Triton (`is_hip() == True`) leave CUs idle with one program per row. Add `reduction_splits` to the Triton backend, config spec, and autotuner heuristics to split a row reduction across a 2-D grid and combine per-program partials on the host.

Add `reduction_splits: list[int] | None = None` to `helion.Config` (`cfg.reduction_splits` returns `[]` when unset), allowing only length-1 powers of two in `[1, 32768]`. Raise `helion.exc.InvalidConfig` mentioning `reduction_splits` for invalid values, wrong arity, `hl.register_tunable("reduction_splits", ...)`, or non-ROCm Triton targets. Gate support to ROCm Triton (`config_spec.supports_config_key("reduction_splits")` is `True` only there; omit from `_flat_fields()` otherwise). Omitting or passing `[1]` normalizes `"reduction_splits"` out of `cfg.config` and emits byte-identical unsplit code.

Keep `config_spec.structural_fingerprint()` identical across splittable vs. unsplittable bindings and searched vs. unsearched shapes. Omit `reduction_splits` and emit unsplit code for structurally ineligible kernels (e.g. `mean`, multiple/chained reductions, extra load masks, non-1-D or extra loop stores, non-zero tile starts, 2-D grids). For unsplittable bindings (mismatched output length, mixed float/int output casts, no whole-row load, dynamic row length), clamp the fragment to `(1, 1)` with `searches_reduction_splits() == False` and drop it in `normalized_config`. Bindings with a statically known reduction dimension (including via `torch._dynamo.mark_static`) remain split-eligible under `static_shapes=False`.

For large splittable reductions, expose a `PowerOfTwoFragment(1, high, 1)` search range (`2 <= high <= 4096`) with `searches_reduction_splits() == True`, emit non-promoted ROCm autotuner seeds, keep `default_config()` unsplit, and still honor explicit `reduction_splits=[S]` on unsearched splittable shapes.

Lower splits on a 2-D grid into a `(rows, P)` workspace holding one uncast accumulator-dtype partial per program (avoiding host name collisions, clamping splits, masking partial boundaries, and avoiding `int32`/`uint32` overflow in program-ID and workspace offsets). Combine immediately on the host via `<out>.detach()`, preserving explicit output casts.

With `load_transform` or `store_transform` in `generate_ast`, emit an unsplit 1-D kernel instead (rolling persistent reductions to fit the split chunk, and raising `InvalidConfig` if the unsplit tile exceeds `max_tensor_numel`). Preserve existing backend capability, heuristic registry, and config-key migration invariants.

CPU tests in `/workspace/helion`: `python3 -m pytest -q test/test_config_spec_keys_migration.py test/test_autotuner_heuristics.py test/test_backend_capabilities.py`.
