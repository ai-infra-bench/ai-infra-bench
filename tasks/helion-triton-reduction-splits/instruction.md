# Add `reduction_splits` Cross-Program Row Reduction Lowering to Helion's Triton Backend

## Problem Description

When a Helion kernel in `/workspace/helion` reduces a small number of very long rows (e.g., `[1, 2**21]` or `[4, 2**19]`) on ROCm Triton targets (`is_hip()` is `True`), a 1-D launch grid assigns all work for each row to a single program, leaving most CUs idle. Currently, Helion's Triton backend has no `reduction_splits` configuration or lowering pass to partition a single row reduction across multiple programs on a 2-D launch grid and combine the per-program partial results on the host.

## Requirements

Implement `reduction_splits` support in Helion's Triton backend, config specification, and autotuner heuristics:

1. **Config Surface and ROCm Triton Gating**:
   - Add optional `reduction_splits: list[int] | None = None` to `helion.Config` (with property `cfg.reduction_splits -> list[int]` returning `[]` when unset).
   - Validate that an explicit entry is a length-1 list containing a power of two in `[1, 32768]`; reject non-powers-of-two, values `> 32768`, or wrong arity with `helion.exc.InvalidConfig` mentioning `reduction_splits`.
   - Omitting `reduction_splits` or passing `[1]` must normalize `"reduction_splits"` out of `cfg.config` and produce byte-identical unsplit code to the default configuration.
   - Gate support to ROCm Triton only (`config_spec.supports_config_key("reduction_splits")` is `True` only when the backend is Triton and `is_hip()` is `True`). On non-ROCm targets, `"reduction_splits"` must be absent from `config_spec._flat_fields()` and explicit `reduction_splits=[4]` must raise `InvalidConfig`.

2. **Structural vs. Binding Eligibility and `structural_fingerprint()` Invariance**:
   - Separate structural pattern eligibility from per-binding splittability so `config_spec.structural_fingerprint()` remains identical across splittable vs. unsplittable bindings of the same kernel (e.g., `out` length `== m` vs `== m + 1`, or `static_shapes=False` with vs. without `torch._dynamo.mark_static(x, 1)`) and across searched vs. unsearched shapes.
   - Reject structurally ineligible kernels (post-reduction scaling such as `mean`, multiple reductions, chained reductions, `extra_mask` on loads, non-1-D output stores, non-zero tile start, additional stores in the loop body, or 2-D root grids): omit `reduction_splits` from `config_spec` and keep code unsplit.
   - Reject unsplittable bindings (output tensor length != tile extent, mixed float/int output cast chains, kernels with no whole-row load—such as pure broadcast `[tile, None] + [None, :]` or `[1, n]` broadcast across `m` rows—or dynamic row length): keep `fragment` clamped to `(1, 1)`, `searches_reduction_splits() == False`, drop `reduction_splits` in `normalized_config`, and emit unsplit code.

3. **Search-Space Bounds and ROCm Autotuner Seeds**:
   - Use `PowerOfTwoFragment(low=1, high=..., default=1)` where `by_length = prev_power_of_2(length) // 256`, `by_programs = next_power_of_2(cdiv(8 * num_sm, max(rows, 1)))`, and `search_high = min(by_length, by_programs, 4096)`.
   - Enable search (`searches_reduction_splits() == True`) iff splittable, per-row loaded bytes `>= 2 MiB` (`1 << 21`), and `search_high >= 2`; otherwise clamp `(1, 1)` while still honoring explicit `Config(..., reduction_splits=[S])` on splittable bindings.
   - Emit non-promoted ROCm Triton autotuner seeds (leaving `default_config()` unsplit) when `searches_reduction_splits()` is `True`, both `rows` and `length` are static `int`, `rows < num_sm`, and `length >= 2048`, with primary split `S = min(next_power_of_2(max(2 * num_sm // max(rows, 1), 2)), prev_power_of_2(length // 1024), 4096)` and secondary `max(S // 4, 2)` (setting `reduction_loops=[None]` when `cdiv(length, candidate) <= 16384`, else `[4096]`).

4. **2-D Grid Lowering, Chunk Clamping, Masking, and Overflow-Safe Indexing**:
   - Clamp effective split `S_eff = min(S, n)`.
   - For persistent reductions (`reduction_loops=[None]`): `chunk = next_power_of_2(cdiv(n, S_eff))`, `P = cdiv(n, chunk)`, launch 2-D grid `(grid_0, P)`, index `offset = pid_1 * chunk`, and apply boundary masking `< n` whenever `chunk * P != n`.
   - For looped reductions (`reduction_loops=[B]`): `chunk = cdiv(cdiv(n, S_eff), B) * B`, `P = cdiv(n, chunk)`, loop `tl.range(begin, begin + tl.minimum(chunk, n - begin), B)` (overflow-safe clamping before adding `chunk` to `begin`), preserving loop boundary masks `< n`.
   - **Signed `int32` Program-ID Widening (including `uint32`!)**: Whenever `index_dtype` is `< 64`-bit (`limit = min(iinfo(index_dtype).max, iinfo(int32).max)`) and `n + chunk > limit`, widen `tl.program_id(1)` to `tl.int64` before multiplying by `chunk` (covering both `int32` and `uint32` host-expanded rows such as `3 << 30`).
   - **Workspace Offset Widening**: Workspace has shape `(rows, P)` indexed as `row * P + pid_1`. Whenever `limit is not None` and `rows * P` is not statically proven `<= limit` (e.g. `65537 * 32768`), widen the row index to `tl.int64` before multiplying by `P`.

5. **Accumulator Dtype Fidelity, Cast Chains, Autograd-Safe Combine, and Namespace Hygiene**:
   - Emit exactly one `tl.store` in the device kernel storing per-program partials into the workspace **before** any narrowing cast, using the reduction's accumulator dtype (`float32` for `fp32`/`fp16` sum, `int64` for `int8`/`bool` sum, `bfloat16` for `bf16` `amax`, etc.).
   - Combine partials on the host immediately after kernel launch with `torch.sum` / `torch.amax` / `torch.amin` along dim `-1`, preserving any explicit intermediate casts (e.g., `(x * w + 1.0).sum(-1).to(torch.float16)` stored into `float32` `out` must retain `.to(torch.float16)` after combining).
   - Write the combined result via `<out>.detach()` (`out=<out>.detach()` or `<out>.detach().copy_(...)`) so tensors with `requires_grad=True` work safely under autograd.
   - Avoid shadowing user host variable names (e.g. if the user defines a variable named `_rsplit_workspace`, allocate the temporary workspace under a distinct non-colliding identifier).

6. **Inductor Load/Store Transform Fallback and Unsplit Tile Limit**:
   - When `generate_ast(..., load_transform=...)` or `store_transform=...` is active on a split config (`S > 1`), emit the kernel **unsplit** (1-D grid, no `tl.program_id(1)`, no workspace/combine).
   - Roll non-pinned persistent reductions into a loop of block size `max(next_power_of_2(cdiv(n, min(S, n))), 2)` (when `< n`), and raise `helion.exc.InvalidConfig` if `max_tensor_numel` would be exceeded by the unsplit tile (e.g., `rows * effective_chunk > max_tensor_numel`).
   - Preserve existing backend capability, heuristic registry, and config-key migration invariants.

## Running Tests Locally

You can run pure-CPU Helion tests inside `/workspace/helion`:

```bash
python3 -m pytest -q test/test_config_spec_keys_migration.py test/test_autotuner_heuristics.py test/test_backend_capabilities.py
```

This is a non-interactive automated evaluation: implement and verify your changes directly without pausing to ask for confirmation.
