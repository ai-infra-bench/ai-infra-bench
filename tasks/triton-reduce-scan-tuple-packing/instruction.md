# Pack Tuple Fields and Share Barriers in Triton Reduce and Scan Lowerings

## Problem Statement

When compiling multi-field tuple `tl.reduce` and `tl.associative_scan` operations that exchange partial results across warps through shared memory, Triton currently lowers each tuple field independently:

- Each tuple field issues its own shared-memory stores, its own CTA synchronization barrier (`bar.sync`), and its own shared-memory loads.
- Narrow and mixed-width tuple fields (such as `(bool, int16, int32, int16)`, `(int8, float16, float32, int8)`, or `(int64, int64)`) are transferred as separate narrow shared-memory transactions instead of being packed into aligned power-of-two wide transactions.
- Inter-warp grouped scans with multiple segments per warp and subword or asymmetric-vectorized shared-memory transfers can choose suboptimal shared-memory swizzling bits that introduce bank conflicts or reduce vectorization width.

### Minimal Reproducer

With `num_warps = 4` and `N = 128`, compiling a 4-field mixed-width tuple reduction currently emits 4 separate `bar.sync` barriers and 4 separate narrow `st.shared` / `ld.shared` transactions on both `sm_80` (A100) and `sm_90`:

```python
import re
import torch
import triton
import triton.language as tl


@triton.jit
def first_valid_combine(a_v, a_r, a_x, a_c, b_v, b_r, b_x, b_c):
    any_v = a_v | b_v
    return any_v, tl.where(a_v, a_r, b_r), tl.where(a_v, a_x, b_x), tl.where(a_v, a_c, b_c)


@triton.jit
def reduce_4field(valid_ptr, row_ptr, val_ptr, col_ptr, ov, orow, oval, ocol, N: tl.constexpr):
    offs = tl.arange(0, N)
    v = tl.load(valid_ptr + offs) != 0
    r = tl.load(row_ptr + offs)
    x = tl.load(val_ptr + offs)
    c = tl.load(col_ptr + offs)
    rv, rr, rx, rc = tl.reduce((v, r, x, c), axis=0, combine_fn=first_valid_combine)
    tl.store(ov, rv.to(tl.int8))
    tl.store(orow, rr)
    tl.store(oval, rx)
    tl.store(ocol, rc)


N = 128
valid = torch.zeros(N, dtype=torch.int8, device="cuda")
valid[73] = 1
row = torch.arange(N, dtype=torch.int16, device="cuda")
val = torch.arange(N, dtype=torch.int32, device="cuda")
col = torch.arange(N, dtype=torch.int16, device="cuda")
ov, orow, oval, ocol = (
    torch.empty(1, dtype=t, device="cuda") for t in (torch.int8, torch.int16, torch.int32, torch.int16)
)
compiled = reduce_4field[(1,)](valid, row, val, col, ov, orow, oval, ocol, N=N, num_warps=4)
ptx = compiled.asm["ptx"]
print("bar.sync:", len(re.findall(r"\b(?:bar\.sync|barrier\.cta\.sync)\b", ptx)))  # currently 4
print("st.shared:", len(re.findall(r"\bst\.shared\b", ptx)))                     # currently 4
print("ld.shared:", len(re.findall(r"\bld\.shared\b", ptx)))                     # currently 4
```

## Requirements

Update the Triton compiler in `/workspace/triton` so that all of the following behavioral requirements hold on CUDA targets (both `sm_80` and the local GPU architecture):

1. **Exact numerical correctness across tuple reductions and scans:**
   - Single-warp and multi-warp (`num_warps` in `{2, 4, 8}`) tuple `tl.reduce` and `tl.associative_scan` kernels (forward and reverse, commutative and non-commutative combiners, mixed element types including `bool`/`i1`, `int8`, `int16`, `float16`, `int32`, `float32`, `int64`) must produce exact outputs matching reference semantics.
   - Multi-tile inter-warp reductions and scans where scratch storage is reused across rounds must remain race-free and numerically exact across repeated launches.
   - Grouped multi-segment inter-warp scans (including interleaved lane/segment layouts and mixed element widths) must produce exact outputs.

2. **Shared CTA barrier synchronization across tuple fields:**
   - Inter-warp shared-memory exchanges for tuple reductions and tuple scans must store all active packed records for a round, synchronize once with a single CTA barrier (`bar.sync` / `barrier.cta.sync`), and then load all active packed records for that round — rather than synchronizing each tuple field independently.
   - When a wide operand requires multiple shared-memory scratch rounds, a protective CTA synchronization barrier must still be emitted before reusing scratch memory for each subsequent round.

3. **Power-of-two shared-memory tuple packing without over-packing:**
   - Compatible tuple fields participating in inter-warp shared-memory exchanges must be packed into naturally aligned power-of-two shared-memory load/store transactions (up to 128 bits wide) to reduce the number of narrow shared-memory accesses.
   - For example, in a 4-field `(i1, i16, i32, i16)` inter-warp tuple reduction, the `i16 + i32 + i16` fields pack into a single 64-bit shared transaction alongside the 1-byte `i1` field (at most 2 shared stores, 2 shared loads, and 1 CTA barrier); in a 3-field `(i64, i64, i64)` tuple reduction, two `i64` fields pack into a 128-bit transaction alongside the third `i64` (at most 2 shared stores, 2 shared loads, and 1 CTA barrier); and in a 2-field `(i64, i64)` inter-warp `tl.associative_scan`, both `i64` fields pack into a 128-bit shared load with 1 CTA barrier.
   - Fields that already saturate a 128-bit vector access per thread must remain unpacked rather than being over-packed past 128 bits.

4. **Bank-conflict-free shared-memory swizzling:**
   - Shared-memory swizzling for grouped inter-warp scan records, subword accesses, and asymmetric-vectorized layout transfers must prioritize bank-conflict-free layouts without regressing 128-bit scratch reuse or asymmetric vector load/store width.

## Offline Build & Verification Workflow

The container runs offline (`TRITON_OFFLINE_BUILD=1`) with prebuilt LLVM and an existing CMake/Ninja build tree configured at `/workspace/triton/build/cmake.linux-x86_64-cpython-3.12`. After editing C++ sources under `/workspace/triton`, rebuild the Python extension and `triton-opt` incrementally offline with:

```bash
ninja -C /workspace/triton/build/cmake.linux-x86_64-cpython-3.12 triton triton-opt
```

Make sure `/workspace/triton/python/triton/_C/libtriton.so` and `/workspace/triton/build/cmake.linux-x86_64-cpython-3.12/bin/triton-opt` are rebuilt and up to date with your final edits, and clear `/tmp/triton-cache` when re-running Python JIT checks after compiler rebuilds.
