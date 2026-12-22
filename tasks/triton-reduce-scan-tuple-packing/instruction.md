# Pack Tuple Fields and Share Barriers in Triton Reduce and Scan Lowering

## Symptom

When Triton lowers multi-operand `tt.reduce` and `tt.scan` operations in `TritonGPUToLLVM`, each tuple field is transferred through shared memory and synchronized independently. This causes:

- Separate shared-memory barriers (`nvvm.barrier` / `rocdl.s.barrier`) per tuple field instead of sharing synchronization across fields active in the same transfer round.
- Unpacked narrow shared-memory stores and loads per field instead of wider packed accesses up to 128 bits.
- Shared-memory bank conflicts and suboptimal swizzle bit selection for grouped inter-warp scan records, sub-word accesses, and asymmetric vectorization.
- Avoidable shared-memory bloat or long register lifetimes when threads scan multiple independent lines.

## Requirements

Update `/workspace/triton` (`include/` and `lib/`) so that:

1. **Tuple Packing**: Pack compatible tuple fields in multi-operand `tt.reduce` and `tt.scan` shared-memory transfers (including grouped inter-warp scans) into power-of-two accesses up to 128 bits, preserving alignment, sub-byte (`i1`) and pointer handling, and common-register vectorization budgets.
2. **Shared Barriers & Scratch Safety**: Store all active packs before a single shared barrier and load them afterward. When any pack needs multiple rounds reusing scratch space, emit a barrier before each subsequent round so prior loads finish before scratch is overwritten.
3. **Swizzling & Semantics**: Maintain conflict-free F2 linear-layout swizzling across NVIDIA (32-bank) and AMD (32/64-bank) targets, keep lowered LLVM/NVVM/ROCDL IR valid, and preserve existing single- and multi-operand behavior.

Pre-warmed Ninja build: `cmake --build /opt/triton-build --target triton-opt TestSwizzling`.
