# Elide Redundant Tile Masks for Whole-Tile Dynamic Device Loops

Helion currently drops per-lane tile masks on `hl.tile(begin, end, block_size=...)` only when the loop extent is statically divisible by `block_size`. For dynamic device loops such as block-sparse attention or clamped walks:

```python
start = blocks[block.id] * stride
end = torch.minimum(start + span, start.new_full([], n))
for tile_n in hl.tile(start, end, block_size=block_n):
    ...
```

the Triton backend (`bound.to_triton_code(config)`) still emits dynamic per-lane bounds masks (`mask_* = ... < end`) and falls back from `tl.make_block_ptr` to masked pointer accesses under `indexing="block_ptr"`, even when the integer arithmetic computing `begin` and `end` proves that `end - begin` is always divisible by `block_size`.

Update `/workspace/helion` so the Triton backend elides redundant dynamic tile masks on whole-tile dynamic device loops—per loop dimension, so mixed multi-dimensional loops drop masks only on provably whole dimensions—and unlocks `tl.make_block_ptr` under `indexing="block_ptr"` when those masks are gone. Support standard scalar integer bound expressions built from products, additions/subtractions, `minimum`/`maximum`, `clamp`/`clamp_min`/`clamp_max`, negation, integer casts, and scalar fills over integer scalars and tensor loads (including both `int32` and `int64` loop index dtypes).

Mask elision must be strictly sound under Helion's FX tracing and Triton's actual lowering and execution semantics. Never drop a tile mask when a partial tile or out-of-bounds lane could execute at runtime, whether because `end - begin` is not provably a multiple of `block_size`, because operands are non-integer, symbolic, or opaque, or because of how bound widths, signedness, and casts behave between tracing and generated Triton code. Preserve existing masking behavior for non-unit loop steps, jagged tiles, explicit mask-forcing backend settings, and non-Triton backends, which must not opt in by default.

This is a CPU-only offline environment; generated Triton code can be exercised via `bound.to_triton_code(...)` using Helion's existing CPU codegen helpers.
