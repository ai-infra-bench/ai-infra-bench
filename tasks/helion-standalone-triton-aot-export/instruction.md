Fix standalone Triton AOT export in Helion so that dependency detection, helper embedding, and multi-variant symbol renaming preserve runtime dependencies and scope hygiene on CPU-only environments without Triton or Helion installed at execution time.

### Problem Summary

Standalone export (`TritonBackend.embedded_helper_source`, `dependency_free_runtime_source`, and `helion.autotuner.aot_compile.generate_standalone_file`) currently fails or produces broken standalone Python modules in several real-world scenarios:

1. **Device helper embedding depends on Triton at export time and mishandles aliasing, scoping, and large kernels**
   - Exporting code that references `helion_triton_helpers` imports `helion.runtime.triton.helpers` at export time, which imports `triton` and fails on CPU-only hosts without Triton installed.
   - Bare references to the helper module (for example `alias = helion_triton_helpers` or passing `helion_triton_helpers` as a value) are missed or downgraded instead of embedding the full helper module.
   - Direct attribute access to only `helion_triton_helpers.device_error` should still use the lightweight `device_error`-only shim without inlining the remaining JIT helpers (such as `integer_full` or `max_propagate_nan`), while any other supported attribute from `helion.runtime.triton.helpers.__all__` or any bare module read must inline the full `helion_triton_helpers` module as a standalone `types.ModuleType` whose functions resolve against that module's globals.
   - Global attribute accesses to unsupported attributes on `helion_triton_helpers` (anything outside `device_error` and `helion.runtime.triton.helpers.__all__`) must raise `ValueError`.
   - Non-global or non-executable occurrences of `helion_triton_helpers`—including string/bytes literals, function parameters/locals/closures, postponed annotations, and class-local bindings that definitely assign `helion_triton_helpers` before reading it—must not trigger helper embedding.
   - In large functions with many names/globals (enough for Python bytecode to emit `EXTENDED_ARG` prefixes, such as >128 names on Python 3.12+ or >256 names generally), global `helion_triton_helpers` attribute detection must still accurately distinguish `device_error`-only access, other supported helper attributes, bare module reads, and unsupported attributes.

2. **Host and runtime helper shims in standalone and multi-variant AOT files**
   - `dependency_free_runtime_source` and `generate_standalone_file` must provide a self-contained `helion` `types.SimpleNamespace` carrying `runtime` (including `_grid_range_length` and the launcher) and any referenced host helpers (`helion.cdiv`, `helion.next_power_of_2`) without leaking helper function names into module globals or requiring `helion` at runtime.
   - Multi-variant AOT files must emit the shared runtime shim and referenced host helper definitions once rather than duplicating them per variant, while kernels that do not call host helpers should not include unused host helper definitions.

3. **Postponed `helion.language as hl` imports vs. class-body fallback reads**
   - Standalone AOT files emit `from __future__ import annotations`. When a variant imports `import helion.language as hl` and `hl` is only referenced inside postponed annotations (including class attribute annotations), that import must be dropped so export succeeds with no `import helion` in the output.
   - When a class body actually reads `hl` from module scope at runtime before binding `hl` locally (for example `value = hl.constexpr; hl = None`), export must reject the unsupported Helion import with `ValueError`.

4. **Scope-hygienic multi-variant AOT symbol renaming and collision checks**
   - `generate_standalone_file` currently uses regex substitution for `<kernel>`, `_helion_<kernel>*`, and `tl.constexpr` constants, which corrupts string/bytes literals, unrelated object attributes, and nested scopes, and does not coordinate fresh names across variants and imports.
   - Symbol renaming for the kernel entrypoint (`<kernel>` -> `_<kernel>_c<i>`, including attribute assignments on the host wrapper), module-bound device symbols (`_helion_<kernel>` and `_helion_<kernel>_*`), and module-level bindings that differ across variants (such as `tl.constexpr` constants or variant-specific helpers) must be syntax- and scope-aware:
     - Preserve string and bytes literals, unrelated object attributes, keyword argument names, and local variables or parameters sharing the same spelling.
     - Rename module-level reads inside f-string expressions while preserving literal text and f-string `=` debug labels.
     - Rename module-level references inside postponed function/module annotations while leaving class-local annotations untouched when a class binds that name locally.
   - Generated variant device names and separated module-level names must reserve identifiers (including locals, parameters, and annotations) and import aliases across all variants so renamed symbols never collide with existing symbols or another variant's imports (including when a single variant defines both `_helion_<kernel>` and `_helion_<kernel>_c0`).
   - If any variant already uses a reserved variant entrypoint name `_<kernel>_c<i>` anywhere (as a definition, assignment, local variable, parameter, annotation name, or class attribute), `generate_standalone_file` must reject the export with `ValueError`.
   - When renaming a module-level name (including the kernel entrypoint name or a differing module-level binding) that also appears as a class attribute:
     - Allow classes that definitely bind the name locally before reading it, preserving the class attribute, its runtime value, and its class-local annotations.
     - Reject with `ValueError` any class body that can read that name from module scope before binding it locally, including read-before-assign (`orig = X; X = 0`), augmented assignment (`X += 1`), conditional binding on only some paths before a read, and Python 3.12+ inlined comprehensions inside a class body (`X = 0; vals = [X for _ in range(1)]`).

### Scope & Verification Expectations

- Keep changes focused on Helion's standalone export and AOT compilation paths under `/workspace/helion/helion/`.
- Existing single-variant and multi-variant standalone export behavior (including static dispatch keys, shared module bindings left unrenamed when identical across variants, `global` declarations, and rejection of unsupported Helion imports or non-renamable differing import bindings) must remain intact.
- Generated standalone files must execute cleanly in a Python environment where neither `helion` nor `triton` is importable (for host-executable code) and without Triton installed during export.
