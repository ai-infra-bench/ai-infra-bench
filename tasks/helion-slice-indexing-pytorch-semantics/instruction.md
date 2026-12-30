Fix tensor slicing in Helion kernels targeting Triton. For example, on a tensor with 48 columns, `x[row, -12:]` should read the last 12 columns and `x[row, 12:70]` should stop at column 48. Compiled kernels can instead access the wrong memory or fail to compile.

Make device-side slice indexing agree with PyTorch for tiled loads, stores and `hl.atomic_add`. Negative bounds count from the end of the indexed dimension, out-of-range bounds clamp, and positive steps select the corresponding elements in order. Preserve the slice dimension even for one element. Empty slices should contribute zero to sums and leave destinations unchanged. Keep in-range slices and `tile.begin:tile.end` working like their ordinary slice and tile equivalents, including on partial tiles.

Handle literal bounds with both static and dynamic tensor shapes. For a single integer kernel argument used as `:k` or `k:`, the same compiled kernel must work across positive, negative and out-of-range values without specializing on the bound. Two independently varying runtime bounds are out of scope.

Reject zero or negative literal steps with `helion.exc.InvalidSliceStep` and tensor values loaded in device code used as bounds with `helion.exc.TensorSliceBound`, with guidance to use `hl.arange` for the latter. Report these errors during binding or compilation, not at launch.

Work in `/workspace/helion`. This is a compiler fix, not a reference-mode workaround. No GPU is needed: the existing CPU codegen tests in `test/test_triton_scalar_codegen.py` show how to supply target capabilities, and generated Triton kernels can run on CPU with `TRITON_INTERPRET=1`. Other backends are out of scope.
