# Elide Redundant Tile Masks for Whole-Tile Dynamic Device Loops in Helion

## Problem Statement

When Helion generates Triton code (`bound.to_triton_code(config)`) for a device loop `hl.tile(begin, end, block_size=...)`, it currently elides per-lane tile masks only when the loop's extent is statically known to be a multiple of `block_size`.

For data-dependent or dynamic bounds—such as block-sparse attention or clamped dynamic walks:

```python
start = blocks[block.id] * stride
end = torch.minimum(start + span, start.new_full([], n))
for tile_n in hl.tile(start, end, block_size=block_n):
    ...
```

even when `begin` and `end` are computed by integer arithmetic that provably makes every executed tile whole (i.e., `end - begin` is provably divisible by `block_size`, such as `stride = 64`, `span = 64`, `n = 256`, `block_n = 32`, or clamped ranges like `stride = 96`, `span = 96`, `n = 256`, `block_n = 32`), Helion still emits redundant dynamic per-lane bounds masks (`mask_* = ... < end`) on loads, reductions, and stores, and falls back from `tl.make_block_ptr` to masked pointer stores under `indexing="block_ptr"`.

## Requirements

Update Helion's Triton compilation pipeline in `/workspace/helion` so that:

1. **Whole-tile mask elision on dynamic device loops**:
   - In the Triton backend, when a device tile loop's `begin` and `end` expressions provably span a whole number of `block_size`-wide tiles for every possible runtime input, elide the redundant dynamic tile mask for that loop dimension.
   - This should handle common integer bound arithmetic over scalar integers and tensor loads (such as products, additions/subtractions, `minimum`/`maximum`, `clamp`/`clamp_min`/`clamp_max`, negation, integer casts, and scalar fills), including aligned block-sparse walks and clamped dynamic ranges.
   - When masks are elided on a whole-tile dynamic loop, `indexing="block_ptr"` stores and loads should be able to use block pointers (`tl.make_block_ptr`) just as they do for statically divisible extents.

2. **Strict soundness under Triton lowering and execution semantics**:
   - **Never** drop a tile mask if any partial tile or out-of-bounds lane could ever execute at runtime.
   - Preserve masks whenever `end - begin` is not provably a multiple of `block_size` (e.g., partial tail, unaligned stride/span, non-divisible clamp bound, floating-point or boolean inputs, non-integer symbolic expressions, or unsupported/opaque ops).
   - Account accurately for fixed-width integer arithmetic, loop index dtypes, and dynamic expressions under Triton's lowering and execution semantics.
   - Preserve existing mask requirements for non-unit loop steps, jagged/ragged tiles, explicit mask-forcing backend settings, and non-Triton backends (which must not opt in by default).

## Verification Scope

Work directly inside `/workspace/helion` (CPU-only offline environment). You can test generated Triton code on CPU via `bound.to_triton_code(...)` (see Helion's existing CPU Triton codegen test helpers). Your changes will be evaluated on:
- Positive mask elision and `make_block_ptr` unlocking across diverse whole-tile dynamic device loops.
- Soundness checks ensuring masks are strictly retained for partial tiles, integer width/signedness/lowering edge cases, non-unit steps, jagged tiles, forced-mask settings, and non-Triton backends.
