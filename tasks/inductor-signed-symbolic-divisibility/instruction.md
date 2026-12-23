# Fix signed symbolic divisibility and caller soundness in PyTorch Inductor

In PyTorch Inductor, symbolic divisibility checks fail on valid derived positive unbacked dimensions and reject compatible tilings.

For example, when an unbacked symbol `start` is bounded to `[2, 2046]` and a derived routing count is `H = 2048 - start`, `H` is strictly positive. However, polynomial GCD can normalize `H` to `start - 2048` (`-H`). Because the current divisibility proof only accepts the positive GCD representative, `SizeVarAllocator.statically_known_multiple_of` returns `False` for expanded integer multiples of `H` (and `-H`), which in turn causes `SIMDKernel.is_compatible` to reject valid tiled kernels for those shapes.

Fix this underlying algebraic proof limitation and ensure all affected Inductor consumers maintain sound semantics and bounded compile cost:

## Required behavior

1. **Signed symbolic divisibility with strictly integral quotients**
   - `SizeVarAllocator.statically_known_multiple_of(numerator, denominator)` must accept either sign of the symbolic denominator (including when polynomial GCD normalizes a derived expression to its negation) **only when** the quotient is provably an integer.
   - Reject fractional multiples (such as half-multiples like `(1/2) * H`, `(-1/2) * H`, or `(3/2) * H`), offset non-multiples (such as `k * H + 1`), and unrelated symbols even when example optimization hints happen to match or divide cleanly.
   - Keep proofs strictly symbolic: do not consult `optimization_hint`, and do not emit new `env.guards` or `env.deferred_runtime_asserts`.
   - `statically_known_multiple_of` establishes only an integral multiple relationship; it does not prove ordering, positivity, or a nonzero divisor domain. Callers must enforce their own domain requirements.

2. **Integer block-count expressions in block analysis**
   - When `BlockPatternMatcher.match_mod_div_block_expr` proves that a range-tree `numel` is divisible by the inner slice dimensions, the solved leading dimension must be represented as an integer quotient expression rather than a rational/reciprocal division expression.
   - For both backed and unbacked symbols, the returned leading dimension must simplify and print as the exact integer expression without reciprocal division.

3. **Sound nonempty-layout stride ordering**
   - Layout stride ordering (`ir.FixedLayout.is_stride_ordered` and `ir.Layout._stride_expr_ge_or_false`) must not treat every provable multiple as `left >= right`. In particular, a zero-capable or negative multiplier violates `left >= right` even when `left` is an integer multiple of `right`.
   - Require a provably positive quotient to conclude `left >= right` from divisibility — except when deciding stride ordering on a layout whose own dimension equals a zero-capable multiplier, where ordering only needs to hold for nonempty tensor instances (whose dimensions are strictly positive).
   - Unrelated zero-capable multipliers on nonempty layouts must be rejected, and standalone `ir.Layout._stride_expr_ge_or_false(left, right)` calls (without layout context) must reject zero-capable or negative multipliers.
   - Preserve the existing invariant that fallback modulo guards do not contain reciprocal powers, and do not consult `optimization_hint` or emit new guards/deferred runtime assertions for symbolic stride-ordering proofs.

4. **Wide-sum compile-cost limit**
   - Preserve cheap whole-expression and per-term divisibility proofs on wide sums (top-level sums with more than 20 terms), including expanded sums where each term is an integer multiple of the denominator (or its negation), while rejecting non-multiples and fractional multiples.
   - When cheap whole-expression and per-term proofs do not succeed on a wide sum, do not invoke expensive polynomial cancellation (`sympy.cancel`). Existing symbol-count limits must remain unchanged.

## Verification

Changes are evaluated on CPU through Inductor's public APIs (`SizeVarAllocator.statically_known_multiple_of`, `SIMDKernel.is_compatible`, `BlockPatternMatcher.match_mod_div_block_expr`, `ir.FixedLayout.is_stride_ordered`, and `ir.Layout._stride_expr_ge_or_false`) with randomized bounds and factors, checking correctness, absence of hints/guards, absence of reciprocal division/guards, and avoidance of `sympy.cancel` on wide sums.
