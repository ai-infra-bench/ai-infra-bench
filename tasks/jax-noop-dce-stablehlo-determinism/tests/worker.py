#!/usr/bin/env python3
"""Unprivileged observation-only verifier worker for jax-noop-dce-stablehlo-determinism.

Runs under uid=65534 (nobody) via setpriv + env -i + python3 -I with the read-only
candidate snapshot appended AFTER stdlib and root-owned site-packages.
Records raw behavioral observations only; all reference calculations and pass/fail
verdicts live in the trusted root parent (grade.py).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import re
import sys
import weakref

import jax
from jax import lax
from jax._src import core
from jax._src.lax.eval_jaxpr import eval_jaxpr_p
from jax.interpreters import partial_eval as pe
import jax.numpy as jnp
import jaxlib
import numpy as np


FUNC_RE = re.compile(r"func\.func ")


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _count_funcs(stablehlo_text: str) -> int:
    return len(FUNC_RE.findall(stablehlo_text))


def _lower_fresh(fn, *specs) -> str:
    return jax.jit(lambda *args: fn(*args)).lower(*specs).as_text()


def _evict_dce_caches_public(count: int = 1200) -> list[tuple[object, object]]:
    """Populate independent outer+inner DCE entries using public JAX APIs."""
    base_inner = jax.make_jaxpr(lambda z: z + 1.0)(1.0).jaxpr

    def outer_tmpl(z):
        return jax.jit(lambda u: u + 1.0)(z)

    tmpl = jax.make_jaxpr(outer_tmpl)(1.0).jaxpr
    pjit_eqn = tmpl.eqns[0]
    keep = []
    for _ in range(count):
        inner = base_inner.replace()
        new_eqn = pjit_eqn.replace(params=dict(pjit_eqn.params, jaxpr=inner))
        outer = tmpl.replace(eqns=[new_eqn])
        pe.dce_jaxpr(outer, [True])
        keep.append((outer, inner))
    return keep


def _build_topologies():
    """Return four distinct nested-jit graph topologies for lowering determinism."""
    x_spec = jax.ShapeDtypeStruct((4, 8), jnp.float32)
    y_i32_spec = jax.ShapeDtypeStruct((4,), jnp.int32)
    y_f32_spec = jax.ShapeDtypeStruct((4,), jnp.float32)
    flag_spec = jax.ShapeDtypeStruct((), jnp.bool_)

    # 1. fori_loop with a leaf @jax.jit step inside the loop body
    @jax.jit
    def step_fn(arr, acc, elem, i):
        return arr.at[i].set(acc), acc + elem

    @jax.jit
    def foo_fori(y):
        def body(i, carry):
            arr, acc = carry
            return step_fn(arr, acc, y[i], i)

        return lax.fori_loop(
            0, y.shape[0], body, (jnp.zeros_like(y), jnp.int32(0))
        )

    @jax.jit
    def bar_fori(x, y):
        arr, acc = foo_fori(y)
        return x * arr.astype(jnp.float32)[:, None], acc.astype(jnp.float32)

    def f_fori(x, y):
        baz, acc = bar_fori(x, y)
        baz, _ = bar_fori(baz + acc, y)
        return baz * 5.0

    def g_fori(x, y):
        baz, acc = bar_fori(x, y)
        return baz - acc

    # 2. lax.cond with leaf @jax.jit branches inside a nested jit
    @jax.jit
    def branch_pos(v):
        return jnp.sin(v) + 1.0, jnp.sum(v)

    @jax.jit
    def branch_neg(v):
        return jnp.cos(v) - 1.0, jnp.sum(v) * 2.0

    @jax.jit
    def mid_cond(x, y, flag):
        a, s = lax.cond(flag, branch_pos, branch_neg, y)
        return x * (a + s)[:, None], s * 3.0

    def f_cond(x, y, flag):
        u, s = mid_cond(x, y, flag)
        u2, _ = mid_cond(u + s, y, flag)
        return u2 * 2.0

    def g_cond(x, y, flag):
        u, s = mid_cond(x, y, flag)
        return u - s

    # 3. lax.scan with leaf @jax.jit step inside a nested jit
    @jax.jit
    def scan_step_leaf(carry, elem):
        c = carry + elem * 0.5
        return c, c * 2.0 + jnp.sin(elem)

    @jax.jit
    def mid_scan(x, y):
        carry, ys = lax.scan(scan_step_leaf, jnp.float32(0.0), y)
        return x * (ys + carry)[:, None], carry * 4.0

    def f_scan(x, y):
        u, c = mid_scan(x, y)
        u2, _ = mid_scan(u + c, y)
        return u2 * 2.0

    def g_scan(x, y):
        u, c = mid_scan(x, y)
        return u - c

    # 4. Pure nested jit (mid -> leaf with primitive ops only)
    @jax.jit
    def leaf_prim(y):
        s = jnp.sin(y) + jnp.cos(y)
        return s * 1.5, jnp.sum(s * s)

    @jax.jit
    def mid_prim(x, y):
        a, b = leaf_prim(y)
        return x * (a + b)[:, None], b - 1.0

    def f_prim(x, y):
        u, b = mid_prim(x, y)
        u2, _ = mid_prim(u + b, y)
        return u2 * 0.5

    def g_prim(x, y):
        u, b = mid_prim(x, y)
        return u - b

    return {
        "fori_loop_jit_step": (f_fori, g_fori, (x_spec, y_i32_spec)),
        "cond_jit_branches": (f_cond, g_cond, (x_spec, y_f32_spec, flag_spec)),
        "scan_jit_step": (f_scan, g_scan, (x_spec, y_f32_spec)),
        "nested_jit_prim": (f_prim, g_prim, (x_spec, y_f32_spec)),
    }


def _run_fresh_lower() -> dict:
    topologies = _build_topologies()
    fresh = {}
    for name, (f_fn, _g_fn, specs) in topologies.items():
        jax.clear_caches()
        text = _lower_fresh(f_fn, *specs)
        fresh[name] = {
            "sha256": _sha256(text),
            "n_funcs": _count_funcs(text),
            "text": text,
        }
    return {
        "jax_file": str(Path(jax.__file__).resolve()),
        "jaxlib_file": str(Path(jaxlib.__file__).resolve()),
        "platforms": [d.platform for d in jax.devices()],
        "fresh_lowerings": fresh,
    }


def _run_determinism_suite(inputs: dict) -> dict:
    topologies = _build_topologies()
    x_arr = jnp.asarray(inputs["x_mat"], dtype=jnp.float32)
    y_i32 = jnp.asarray(inputs["y_i32"], dtype=jnp.int32)
    y_f32 = jnp.asarray(inputs["y_f32"], dtype=jnp.float32)

    results = {}
    for name, (f_fn, g_fn, specs) in topologies.items():
        jax.clear_caches()
        _lower_fresh(g_fn, *specs)
        _k1 = _evict_dce_caches_public(1200)
        _lower_fresh(g_fn, *specs)
        _k2 = _evict_dce_caches_public(1200)
        with_history = _lower_fresh(f_fn, *specs)

        jax.clear_caches()
        after_clear = _lower_fresh(f_fn, *specs)

        if name == "fori_loop_jit_step":
            num_out = np.asarray(jax.jit(f_fn)(x_arr, y_i32)).tolist()
        elif name == "cond_jit_branches":
            num_out = {
                "true": np.asarray(jax.jit(f_fn)(x_arr, y_f32, jnp.bool_(True))).tolist(),
                "false": np.asarray(jax.jit(f_fn)(x_arr, y_f32, jnp.bool_(False))).tolist(),
            }
        else:
            num_out = np.asarray(jax.jit(f_fn)(x_arr, y_f32)).tolist()

        results[name] = {
            "with_history_sha256": _sha256(with_history),
            "after_clear_sha256": _sha256(after_clear),
            "with_history_n_funcs": _count_funcs(with_history),
            "after_clear_n_funcs": _count_funcs(after_clear),
            "with_history_text": with_history,
            "after_clear_text": after_clear,
            "numeric_output": num_out,
        }
    return results


def _safe_eval_jaxpr(dced_jaxpr, consts, *args) -> list[float] | None:
    if len(dced_jaxpr.invars) != len(args):
        return None
    return [float(np.asarray(v)) for v in core.eval_jaxpr(dced_jaxpr, consts, *args)]


def _run_dce_semantics_suite(inputs: dict) -> dict:
    a_val = float(inputs["scalar_a"])
    b_val = float(inputs["scalar_b"])
    a = jnp.float32(a_val)
    b = jnp.float32(b_val)

    obs = {}

    # 1. True no-op DCE with multiple inputs and outputs
    def f_noop(x, y):
        return jnp.sin(x) * y, x + y

    closed = jax.make_jaxpr(f_noop)(a, b)
    jp = closed.jaxpr
    dced, used = pe.dce_jaxpr(jp, [True, True])
    ev = _safe_eval_jaxpr(dced, closed.consts, a, b)
    obs["noop_multi"] = {
        "is_same": dced is jp,
        "used_inputs": list(used),
        "n_invars": len(dced.invars),
        "n_outvars": len(dced.outvars),
        "n_eqns": len(dced.eqns),
        "eval_result": ev,
    }

    # 2. Unused input with instantiate=True (no-op) vs instantiate=False (pruned)
    def f_unused_in(x, y):
        return jnp.sin(x) + 1.0

    closed_u = jax.make_jaxpr(f_unused_in)(a, b)
    jp_u = closed_u.jaxpr
    dced_inst, used_inst = pe.dce_jaxpr(jp_u, [True], instantiate=True)
    obs["noop_instantiate"] = {
        "is_same": dced_inst is jp_u,
        "used_inputs": list(used_inst),
        "n_invars": len(dced_inst.invars),
        "n_outvars": len(dced_inst.outvars),
        "n_eqns": len(dced_inst.eqns),
    }

    dced_prune_in, used_prune_in = pe.dce_jaxpr(jp_u, [True], instantiate=False)
    ev_prune_in = _safe_eval_jaxpr(dced_prune_in, closed_u.consts, a)
    obs["prune_unused_input"] = {
        "is_same": dced_prune_in is jp_u,
        "used_inputs": list(used_prune_in),
        "orig_n_invars": len(jp_u.invars),
        "n_invars": len(dced_prune_in.invars),
        "n_outvars": len(dced_prune_in.outvars),
        "n_eqns": len(dced_prune_in.eqns),
        "eval_result": ev_prune_in,
    }

    # 3. Dead output pruning
    def f_dead_out(x, y):
        return jnp.sin(x) + 2.0, jnp.cos(y) * 3.0

    closed_do = jax.make_jaxpr(f_dead_out)(a, b)
    jp_do = closed_do.jaxpr
    dced_do, used_do = pe.dce_jaxpr(jp_do, [True, False])
    ev_do = _safe_eval_jaxpr(dced_do, closed_do.consts, a)
    obs["prune_dead_output"] = {
        "is_same": dced_do is jp_do,
        "used_inputs": list(used_do),
        "orig_n_invars": len(jp_do.invars),
        "n_invars": len(dced_do.invars),
        "orig_n_outvars": len(jp_do.outvars),
        "n_outvars": len(dced_do.outvars),
        "orig_n_eqns": len(jp_do.eqns),
        "n_eqns": len(dced_do.eqns),
        "eval_result": ev_do,
    }

    # 4. Dead internal equations with ALL inputs and ALL outputs used
    def f_dead_internal(x, y):
        _unused = jnp.sin(x) * jnp.cos(y)
        return x + y

    closed_di = jax.make_jaxpr(f_dead_internal)(a, b)
    jp_di = closed_di.jaxpr
    dced_di, used_di = pe.dce_jaxpr(jp_di, [True])
    ev_di = _safe_eval_jaxpr(dced_di, closed_di.consts, a, b)
    obs["prune_dead_internal_eqn"] = {
        "is_same": dced_di is jp_di,
        "used_inputs": list(used_di),
        "orig_n_eqns": len(jp_di.eqns),
        "n_eqns": len(dced_di.eqns),
        "eval_result": ev_di,
    }

    # 5. Nested jit equation rewritten while outer len(eqns), used_inputs, used_outputs stay all True
    @jax.jit
    def inner_two_outs(x, y):
        return jnp.sin(x) + y, jnp.cos(x) * y

    def outer_drop_second(x, y):
        u, _ = inner_two_outs(x, y)
        return u

    closed_nest = jax.make_jaxpr(outer_drop_second)(a, b)
    jp_nest = closed_nest.jaxpr
    dced_nest, used_nest = pe.dce_jaxpr(jp_nest, [True])
    orig_inner_jp = jp_nest.eqns[0].params["jaxpr"]
    dced_inner_jp = dced_nest.eqns[0].params["jaxpr"]
    ev_nest = _safe_eval_jaxpr(dced_nest, closed_nest.consts, a, b)
    obs["prune_nested_pjit_dead_output"] = {
        "is_same": dced_nest is jp_nest,
        "used_inputs": list(used_nest),
        "orig_n_eqns": len(jp_nest.eqns),
        "n_eqns": len(dced_nest.eqns),
        "orig_eqn_n_outvars": len(jp_nest.eqns[0].outvars),
        "dced_eqn_n_outvars": len(dced_nest.eqns[0].outvars),
        "orig_inner_n_outvars": len(orig_inner_jp.outvars),
        "dced_inner_n_outvars": len(dced_inner_jp.outvars),
        "orig_inner_n_eqns": len(orig_inner_jp.eqns),
        "dced_inner_n_eqns": len(dced_inner_jp.eqns),
        "eval_result": ev_nest,
    }

    # 6. All outputs dead
    dced_none, used_none = pe.dce_jaxpr(jp_do, [False, False])
    obs["prune_all_dead"] = {
        "is_same": dced_none is jp_do,
        "used_inputs": list(used_none),
        "n_invars": len(dced_none.invars),
        "n_outvars": len(dced_none.outvars),
        "n_eqns": len(dced_none.eqns),
    }

    # 7. Nontrivial cond DCE (drops unused second output & unused second input)
    def f_cond_dce(x1, x2):
        return lax.cond(
            x1 > 0,
            lambda u, v: (jnp.sin(u), jnp.sin(v)),
            lambda u, v: (jnp.cos(u), jnp.sin(u)),
            x1,
            x2,
        )

    closed_cd = jax.make_jaxpr(f_cond_dce)(a, b)
    jp_cd = closed_cd.jaxpr
    dced_cd, used_cd = pe.dce_jaxpr(jp_cd, [True, False])
    ev_cd = _safe_eval_jaxpr(dced_cd, closed_cd.consts, a)
    obs["prune_cond_nontrivial"] = {
        "is_same": dced_cd is jp_cd,
        "used_inputs": list(used_cd),
        "orig_n_invars": len(jp_cd.invars),
        "n_invars": len(dced_cd.invars),
        "n_outvars": len(dced_cd.outvars),
        "eval_result": ev_cd,
    }

    return obs


def _run_gc_reclamation_suite(inputs: dict) -> dict:
    # 1. Core partial_eval DCE cache weakref reclamation
    core_trials = []
    for k in range(3):
        def _once_core(offset=float(k + 1)):
            def f(x, y):
                return jnp.sin(x) * y + offset, x + y

            jp = jax.make_jaxpr(f)(1.0, 2.0).jaxpr
            dced, used = pe.dce_jaxpr(jp, [True, True])
            is_same = dced is jp
            ref = weakref.ref(jp)
            return is_same, list(used), ref

        is_same, used, ref = _once_core()
        gc.collect()
        gc.collect()
        core_trials.append({
            "noop_is_same": is_same,
            "used_inputs": used,
            "reclaimed": ref() is None,
        })

    # 2. pjit DCE cache weakref reclamation
    pjit_trials = []
    for k in range(3):
        def _once_pjit(offset=float(k + 1)):
            inner_fn = jax.jit(lambda z: jnp.sin(z) * 2.0 + offset)

            def g(x):
                return inner_fn(x) + 1.0

            outer_jp = jax.make_jaxpr(g)(1.0).jaxpr
            (pjit_eqn,) = [e for e in outer_jp.eqns if "jaxpr" in e.params]
            inner_jp = pjit_eqn.params["jaxpr"]
            dced_outer, _ = pe.dce_jaxpr(outer_jp, [True])
            (dced_eqn,) = [e for e in dced_outer.eqns if "jaxpr" in e.params]
            inner_is_same = dced_eqn.params["jaxpr"] is inner_jp
            ref_inner = weakref.ref(inner_jp)
            ref_outer = weakref.ref(outer_jp)
            return inner_is_same, ref_inner, ref_outer

        inner_same, ref_inner, ref_outer = _once_pjit()
        gc.collect()
        gc.collect()
        pjit_trials.append({
            "inner_is_same": inner_same,
            "inner_reclaimed": ref_inner() is None,
            "outer_reclaimed": ref_outer() is None,
        })

    # 3. Closed-call DCE cache weakref reclamation (via eval_jaxpr_p -> dce_jaxpr_closed_call_rule)
    closed_call_trials = []
    for k in range(3):
        def _once_cc(offset=float(k + 1)):
            def inner_fn(x):
                return jnp.cos(x) * 2.0 + offset

            closed = jax.make_jaxpr(inner_fn)(1.0)
            inner_jp = closed.jaxpr

            def outer_fn(x):
                return eval_jaxpr_p.bind(*closed.consts, x, call_jaxpr=inner_jp)

            outer_jp = jax.make_jaxpr(outer_fn)(1.0).jaxpr
            dced_outer, _ = pe.dce_jaxpr(outer_jp, [True])
            dced_inner = dced_outer.eqns[0].params["call_jaxpr"]
            inner_is_same = dced_inner is inner_jp
            ref_inner = weakref.ref(inner_jp)
            return inner_is_same, ref_inner

        inner_same, ref_inner = _once_cc()
        gc.collect()
        gc.collect()
        closed_call_trials.append({
            "inner_is_same": inner_same,
            "inner_reclaimed": ref_inner() is None,
        })

    # 4. End-to-end live device-array reclamation (cond + nested jit closing over device array)
    scale = float(inputs["scalar_a"])
    gc.collect()
    gc.collect()
    live_before = len(jax.live_arrays())
    live_after = []
    cond_vals = []
    for step in range(4):
        def _run_cond_once(s=scale + step):
            data = jax.device_put(np.full((256,), s, dtype=np.float32))

            def g():
                return lax.cond(
                    True,
                    jax.jit(lambda: data[0] + 1.0),
                    lambda: data[1] - 1.0,
                )

            jg = jax.jit(g)
            out = jg().block_until_ready()
            val = float(np.asarray(out))
            jg.clear_cache()
            del g, jg, data, out
            return val

        cond_vals.append(_run_cond_once())
        gc.collect()
        gc.collect()
        live_after.append(len(jax.live_arrays()))

    return {
        "core_dce": core_trials,
        "pjit_dce": pjit_trials,
        "closed_call_dce": closed_call_trials,
        "cond_live_arrays": {
            "before": live_before,
            "after_each_iter": live_after,
            "values": cond_vals,
        },
    }


def _run_cache_sanity_suite() -> dict:
    def f(x, y):
        return jnp.sin(x) * y, jnp.cos(y) + x

    jp = jax.make_jaxpr(f)(1.0, 2.0).jaxpr
    noop_results = [pe.dce_jaxpr(jp, [True, True]) for _ in range(5)]
    noop_all_same = all(r[0] is jp for r in noop_results)
    noop_used = [list(r[1]) for r in noop_results]

    pruned_1, used_1 = pe.dce_jaxpr(jp, [True, False])
    pruned_2, used_2 = pe.dce_jaxpr(jp, [True, False])

    return {
        "noop_repeat_all_same": noop_all_same,
        "noop_repeat_used_inputs": noop_used,
        "pruned_is_not_orig": pruned_1 is not jp,
        "same_cached_pruned_obj": pruned_1 is pruned_2,
        "pruned_used_inputs_1": list(used_1),
        "pruned_used_inputs_2": list(used_2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    payload = json.loads(args.input.read_text(encoding="utf-8"))
    run_nonce = payload["run_nonce"]
    mode = payload.get("mode", "full")

    if mode == "fresh_lower":
        obs = {
            "run_nonce": run_nonce,
            "mode": mode,
            **_run_fresh_lower(),
        }
    elif mode == "full":
        obs = {
            "run_nonce": run_nonce,
            "mode": mode,
            "jax_file": str(Path(jax.__file__).resolve()),
            "jaxlib_file": str(Path(jaxlib.__file__).resolve()),
            "platforms": [d.platform for d in jax.devices()],
            "determinism": _run_determinism_suite(payload),
            "dce_semantics": _run_dce_semantics_suite(payload),
            "gc_reclamation": _run_gc_reclamation_suite(payload),
            "cache_sanity": _run_cache_sanity_suite(),
        }
    else:
        raise ValueError(f"unsupported worker mode: {mode!r}")

    args.output.write_text(json.dumps(obs, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
