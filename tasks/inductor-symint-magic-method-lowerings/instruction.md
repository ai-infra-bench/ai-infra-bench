# Support SymInt Arguments for Inductor Magic-Method Lowerings

In `/workspace/pytorch`, PyTorch Inductor's graph interpreters (`GraphLowering` and
`PointwiseSubgraphLowering`) store symbolic scalar node outputs in their execution
`env` as `sympy.Expr` rather than PyTorch `SymTypes` (`torch.SymInt`,
`torch.SymFloat`, `torch.SymBool`). Because `fetch_args_kwargs_from_env` reads
directly from `env`, lowerings receive `sympy.Expr` even when the FX graph nodes
carry `SymTypes` in `meta["val"]`. As a result, magic-method lowerings either
short-circuit to `node.meta["val"].node.expr` or unwrap arguments to `sympy.Expr`
and call `SymNode`'s underlying sympy helpers instead of executing the real Python
operator on `SymTypes`.

Implement opt-in `SymTypes` argument passing for Inductor lowerings and migrate all
magic-method lowerings to use it, preserving compatibility with legacy `sympy.Expr`
lowerings, user lowerings, and subgraph lowering overrides.

## Required Behavior

1. **Opt-in `symint_args` parameter on `register_lowering`**
   - Update `torch._inductor.lowering.register_lowering` (and its underlying
     registration helper) to accept `symint_args: bool = False`.
   - When an op is registered with `symint_args=True` in the global
     `torch._inductor.lowering.lowerings` dict:
     - During lowering in `GraphLowering` and `PointwiseSubgraphLowering`, pass
       symbolic scalar inputs (`torch.SymInt`, `torch.SymFloat`, `torch.SymBool`)
       from each FX input node's `meta["val"]` directly to the lowering instead of
       the `sympy.Expr` stored in `env`.
     - Convert any `SymTypes` values in the lowering's return value (including nested
       containers such as tuples, lists, and dicts) back to `sympy.Expr` before
       returning and storing in `env`.
   - When an op is registered with `symint_args=False` (the default):
     - If called directly with any `SymTypes` arguments (top-level or nested inside
       lists, tuples, or dicts), convert them to `sympy.Expr` before invoking the
       underlying lowering function.
   - Registry isolation and updates:
     - Only registrations targeting the global `lowerings` dict may change whether an
       op is treated as accepting `SymTypes` arguments during graph/subgraph
       lowering. Passing a custom `lowering_dict` must leave the global dispatch mode
       unchanged.
     - Re-registering an op in the global `lowerings` dict with default
       `symint_args=False` must revert it back to receiving `sympy.Expr`.

2. **Missing `meta["val"]` failure behavior**
   - While fetching symbolic arguments for an op registered with `symint_args=True`,
     if an FX input node resolves to a non-numeric `sympy.Basic` value in `env` but
     does not carry a `SymType` in `node.meta["val"]`, raise an `AssertionError`
     stating that the target requires a `SymType` in `meta['val']` for that input
     node. Do not silently fall back to `sympy.Expr`.

3. **Magic-method lowerings**
   - Register every operator in `torch.fx.experimental.sym_node.magic_methods`
     (mapped via `method_to_operator`) with `symint_args=True`, invoking the operator
     directly on the received `SymTypes` arguments instead of short-circuiting to
     `node.meta["val"].node.expr` or unwrapping to `sympy.Expr` helper functions.
   - Support backed, unbacked, and negative symbolic operands across all magic
     methods (including arithmetic, bitwise/shift, rounding, math, comparison,
     `sym_min`, `sym_max`, `sym_not`, and `sym_ite`).

4. **Strict no-extra-guards invariant**
   - Lowering magic methods on backed and unbacked `SymInt` values must not add any
     new `shape_env.guards` or `shape_env.deferred_runtime_asserts` during
     `GraphLowering.run`.

5. **User lowerings compatibility (`GraphLowering`)**
   - If `target` is present in `torch._inductor.lowering.user_lowerings`, the user
     lowering callback must still receive `sympy.Expr` (not `SymTypes`) even when
     `target` is registered with `symint_args=True` in the global `lowerings` dict.
   - If the user lowering returns `None` and dispatch falls through to the built-in
     lowering in `lowerings[target]`, the built-in lowering must still receive the
     original `SymTypes` arguments (do not overwrite the shared `args`/`kwargs`
     in place).

6. **Subgraph lowering compatibility (`PointwiseSubgraphLowering`)**
   - When lowering a node in `torch._inductor.subgraph_lowering.PointwiseSubgraphLowering`,
     pass `SymTypes` from `meta["val"]` when `n.target` is registered with
     `symint_args=True` in the global `lowerings` dict **and** is not overridden in
     `self.additional_lowerings`.
   - When `n.target` is overridden in `self.additional_lowerings`, preserve the
     existing behavior of passing `sympy.Expr` from `env`.

## Scope and Constraints

- Only edit the PyTorch Python source files under `/workspace/pytorch/torch/_inductor/`
  as needed (`graph.py`, `lowering.py`, `subgraph_lowering.py`).
- Preserve existing non-symbolic lowering behavior and do not introduce CUDA
  requirements; all targeted behavior runs end-to-end on CPU.
- Do not hardcode special cases for specific operators, shapes, or test names.
- Verification checks observable behavior and contracts (not private helper or
  global registry names).
