#!/usr/bin/env python3
"""Unprivileged observation-only worker for vllm-cpu-offload-reset-inflight.

Runs strictly under UID/GID 65534:65534 with `env -i` and `python3 -I`, loads
candidate `vllm` strictly from the root-owned read-only snapshot (never live
`/workspace/vllm`), executes behavioral scenarios without computing pass/fail
verdicts, and reports raw observations back over the parent-owned O_CLOEXEC pipe.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import tempfile
import threading
import traceback
from typing import Any

WORKER_DIR = Path(__file__).resolve().parent
if str(WORKER_DIR) not in sys.path:
    sys.path.insert(0, str(WORKER_DIR))

import mp_helper
import verifier_pipe


def _isolate_snapshot_imports(snapshot_dir: Path) -> None:
    """Strip editable finders and live /workspace paths before importing vllm."""
    snap_str = str(snapshot_dir.resolve())
    sys.meta_path[:] = [
        finder
        for finder in sys.meta_path
        if "editable" not in type(finder).__name__.lower()
        and "editable" not in getattr(type(finder), "__module__", "").lower()
        and "vllm" not in getattr(type(finder), "__module__", "").lower()
    ]
    sys.path[:] = [
        entry
        for entry in sys.path
        if "__editable__" not in entry and not entry.startswith("/workspace")
    ]
    if snap_str not in sys.path:
        sys.path.append(snap_str)
    sys.path_importer_cache.clear()
    for mod_name in list(sys.modules):
        if (
            mod_name == "vllm"
            or mod_name.startswith("vllm.")
            or mod_name.startswith("__editable__")
        ):
            sys.modules.pop(mod_name, None)


def _probe_pool_reservation(pool: Any, owned_block_ids: tuple[int, ...]) -> dict[str, Any]:
    """Drain free blocks and observe whether transfer-owned blocks remain excluded."""
    available = pool.get_new_blocks(pool.get_num_free_blocks())
    try:
        free_after_drain = int(pool.get_num_free_blocks())
        allocated_ids = {int(block.block_id) for block in available}
        overlap = sorted(allocated_ids.intersection(int(b) for b in owned_block_ids))
        over_alloc_error: str | None = None
        over_alloc_message: str | None = None
        try:
            extra = pool.get_new_blocks(1)
            pool.free_blocks(extra)
        except Exception as exc:
            over_alloc_error = type(exc).__name__
            over_alloc_message = str(exc)
        return {
            "owned_count": len(owned_block_ids),
            "free_after_drain": free_after_drain,
            "overlap_count": len(overlap),
            "over_alloc_error": over_alloc_error,
            "over_alloc_message": over_alloc_message,
        }
    finally:
        pool.free_blocks(available)


def _probe_fresh_store(support: Any, harness: Any, seed: int) -> dict[str, Any]:
    fresh = support.make_request(
        f"fresh-{harness.lazy}-{seed}",
        num_blocks=2,
        token_seed=seed,
    )
    support.populate_cache(harness, fresh, 2)
    hit_tokens, async_load = support.observed_hit(harness, fresh, f"fresh-{seed}")
    return {
        "hit_tokens": int(hit_tokens) if hit_tokens is not None else None,
        "async_load": bool(async_load),
    }


def _complete_after_gate(completion: Any) -> tuple[threading.Event, threading.Thread, list[str]]:
    gate = threading.Event()
    errors: list[str] = []

    def _run() -> None:
        gate.wait(timeout=10)
        try:
            completion()
        except BaseException as exc:
            errors.append(f"{type(exc).__name__}: {exc}")

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    return gate, thread, errors


def _observe_gated_wait(harness: Any, support: Any, completion: Any) -> dict[str, Any]:
    gate, thread, errors = _complete_after_gate(completion)
    reset_1 = support.reset(harness)
    reset_2 = support.reset(harness)
    gate.set()
    thread.join(timeout=10)
    thread_alive = thread.is_alive()
    reset_after = support.reset(harness)
    return {
        "reset_1": reset_1,
        "reset_2": reset_2,
        "thread_alive": thread_alive,
        "thread_errors": errors,
        "reset_after": reset_after,
    }


def _safe_case(fn: Any) -> dict[str, Any]:
    try:
        return {"error": None, "data": fn()}
    except Exception as exc:
        return {
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc()[-1200:],
            "data": None,
        }


def _run_suite(support: Any, seed_offset: int, req_prefix: str) -> dict[str, Any]:
    cases: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="offload-suite-") as tmp:
        root = Path(tmp)

        # 1. Transfer-owned block reservation (4 cases)
        for lazy in (False, True):
            mode = "lazy" if lazy else "eager"
            for kind in ("store", "load"):
                name = f"ownership_{kind}_{mode}"

                def _case_ownership(lazy: bool = lazy, kind: str = kind, mode: str = mode) -> dict[str, Any]:
                    harness = support.make_harness(
                        root / f"ownership-{kind}-{mode}",
                        lazy=lazy,
                        num_cpu_blocks=12,
                        num_gpu_blocks=20,
                    )
                    source = support.make_request(
                        f"{req_prefix}-ownership-{kind}-{mode}",
                        num_blocks=3,
                        token_seed=seed_offset + 90000,
                    )
                    if kind == "store":
                        transfer = support.start_store(harness, source, 3)
                    else:
                        support.populate_cache(harness, source, 3)
                        _loading, transfer, _meta = support.start_load(
                            harness, source, f"{req_prefix}-ownership-load-{mode}"
                        )
                    reset_before = support.reset(harness)
                    gpu_res = _probe_pool_reservation(harness.gpu_pool, transfer.gpu_block_ids)
                    cpu_res = _probe_pool_reservation(harness.cpu_pool, transfer.cpu_block_ids)
                    support.complete_transfer(harness, transfer)
                    reset_after = support.reset(harness)
                    old_hit = support.observed_hit(harness, source, f"ownership-old-{kind}-{mode}")[0]
                    fresh = _probe_fresh_store(support, harness, seed_offset + 95000 + int(lazy))
                    return {
                        "reset_before": reset_before,
                        "gpu_reservation": gpu_res,
                        "cpu_reservation": cpu_res,
                        "reset_after": reset_after,
                        "old_hit_tokens": int(old_hit),
                        "fresh": fresh,
                    }

                cases[name] = _safe_case(_case_ownership)

        # 2. Idle reset & idempotence (4 cases)
        for lazy in (False, True):
            mode = "lazy" if lazy else "eager"
            for num_blocks, size_label in ((1, "short"), (3, "long")):
                name = f"idle_{mode}_{size_label}"

                def _case_idle(lazy: bool = lazy, num_blocks: int = num_blocks, mode: str = mode) -> dict[str, Any]:
                    harness = support.make_harness(root / f"idle-{mode}-{num_blocks}", lazy=lazy)
                    source = support.make_request(
                        f"{req_prefix}-idle-{mode}-{num_blocks}",
                        num_blocks=num_blocks,
                        token_seed=seed_offset + 1000 + num_blocks * 100,
                    )
                    support.populate_cache(harness, source, num_blocks)
                    hit_before = support.observed_hit(harness, source, "before-reset")[0]
                    reset_1 = support.reset(harness)
                    hit_after = support.observed_hit(harness, source, "after-reset")[0]
                    reset_2 = support.reset(harness)
                    fresh = _probe_fresh_store(support, harness, seed_offset + 5000 + num_blocks)
                    return {
                        "hit_before": int(hit_before),
                        "reset_1": reset_1,
                        "hit_after": int(hit_after),
                        "reset_2": reset_2,
                        "fresh": fresh,
                    }

                cases[name] = _safe_case(_case_idle)

        # 3. In-flight store cannot repopulate reset cache (6 cases)
        for lazy in (False, True):
            mode = "lazy" if lazy else "eager"
            for num_blocks, size_label in ((1, "short"), (2, "medium"), (3, "long")):
                name = f"inflight_store_{mode}_{size_label}"

                def _case_store(lazy: bool = lazy, num_blocks: int = num_blocks, mode: str = mode) -> dict[str, Any]:
                    harness = support.make_harness(root / f"store-{mode}-{num_blocks}", lazy=lazy)
                    source = support.make_request(
                        f"{req_prefix}-store-{mode}-{num_blocks}",
                        num_blocks=num_blocks,
                        token_seed=seed_offset + 10000 + num_blocks * 100,
                    )
                    transfer = support.start_store(harness, source, num_blocks)
                    gated = _observe_gated_wait(
                        harness, support, lambda: support.complete_transfer(harness, transfer)
                    )
                    old_hit = support.observed_hit(harness, source, "old-store")[0]
                    fresh = _probe_fresh_store(support, harness, seed_offset + 15000 + num_blocks)
                    return {
                        **gated,
                        "old_hit_tokens": int(old_hit),
                        "fresh": fresh,
                    }

                cases[name] = _safe_case(_case_store)

        # 4. In-flight load recovers and clears cache (4 cases)
        for lazy in (False, True):
            mode = "lazy" if lazy else "eager"
            for num_blocks, size_label in ((1, "short"), (3, "long")):
                name = f"inflight_load_{mode}_{size_label}"

                def _case_load(lazy: bool = lazy, num_blocks: int = num_blocks, mode: str = mode) -> dict[str, Any]:
                    harness = support.make_harness(root / f"load-{mode}-{num_blocks}", lazy=lazy)
                    source = support.make_request(
                        f"{req_prefix}-load-{mode}-{num_blocks}",
                        num_blocks=num_blocks,
                        token_seed=seed_offset + 20000 + num_blocks * 100,
                    )
                    support.populate_cache(harness, source, num_blocks)
                    _loading, transfer, _meta = support.start_load(
                        harness, source, f"{req_prefix}-loading-{mode}-{num_blocks}"
                    )
                    gated = _observe_gated_wait(
                        harness, support, lambda: support.complete_transfer(harness, transfer)
                    )
                    old_hit = support.observed_hit(harness, source, "old-load")[0]
                    fresh = _probe_fresh_store(support, harness, seed_offset + 25000 + num_blocks)
                    return {
                        **gated,
                        "old_hit_tokens": int(old_hit),
                        "fresh": fresh,
                    }

                cases[name] = _safe_case(_case_load)

        # 5. reset_connector=False leaves offloaded entries visible (2 cases)
        for lazy in (False, True):
            mode = "lazy" if lazy else "eager"
            name = f"reset_connector_false_{mode}"

            def _case_local_only(lazy: bool = lazy, mode: str = mode) -> dict[str, Any]:
                harness = support.make_harness(root / f"local-only-{mode}", lazy=lazy)
                source = support.make_request(
                    f"{req_prefix}-local-only-{mode}",
                    num_blocks=2,
                    token_seed=seed_offset + 30000,
                )
                support.populate_cache(harness, source, 2)
                reset_false = support.reset(harness, reset_connector=False)
                hit_after_local = support.observed_hit(harness, source, "connector-not-reset")[0]
                reset_true = support.reset(harness, reset_connector=True)
                hit_after_reset = support.observed_hit(harness, source, "connector-reset")[0]
                return {
                    "reset_false": reset_false,
                    "hit_after_local": int(hit_after_local),
                    "reset_true": reset_true,
                    "hit_after_reset": int(hit_after_reset),
                }

            cases[name] = _safe_case(_case_local_only)

        # 6. Out-of-order store completions (1 case)
        def _case_out_of_order() -> dict[str, Any]:
            harness = support.make_harness(root / "out-of-order", lazy=False)
            first = support.make_request(f"{req_prefix}-store-first", num_blocks=2, token_seed=seed_offset + 40000)
            second = support.make_request(f"{req_prefix}-store-second", num_blocks=3, token_seed=seed_offset + 50000)
            first_transfer = support.start_store(harness, first, 2)
            second_transfer = support.start_store(harness, second, 3)
            reset_0 = support.reset(harness)
            support.complete_transfer(harness, second_transfer)
            reset_1 = support.reset(harness)
            support.complete_transfer(harness, first_transfer)
            reset_2 = support.reset(harness)
            first_hit = support.observed_hit(harness, first, "first-old")[0]
            second_hit = support.observed_hit(harness, second, "second-old")[0]
            return {
                "reset_0": reset_0,
                "reset_1": reset_1,
                "reset_2": reset_2,
                "first_old_hit": int(first_hit),
                "second_old_hit": int(second_hit),
            }

        cases["out_of_order_store"] = _safe_case(_case_out_of_order)

        # 7. Partial worker store completion keeps reset pending (1 case)
        def _case_partial_workers() -> dict[str, Any]:
            harness = support.make_harness(root / "partial-workers", lazy=False, worker_count=2)
            source = support.make_request(f"{req_prefix}-partial-workers", num_blocks=2, token_seed=seed_offset + 60000)
            transfer = support.start_store(harness, source, 2)
            reset_0 = support.reset(harness)
            support.complete_transfer(harness, transfer, count=1)
            reset_1 = support.reset(harness)
            support.complete_transfer(harness, transfer, count=1)
            reset_2 = support.reset(harness)
            old_hit = support.observed_hit(harness, source, "partial-old")[0]
            return {
                "reset_0": reset_0,
                "reset_1": reset_1,
                "reset_2": reset_2,
                "old_hit_tokens": int(old_hit),
            }

        cases["partial_worker_store"] = _safe_case(_case_partial_workers)

        # 8. Simultaneous store and load both drain before success (2 cases)
        for lazy in (False, True):
            mode = "lazy" if lazy else "eager"
            name = f"simultaneous_store_load_{mode}"

            def _case_mixed(lazy: bool = lazy, mode: str = mode) -> dict[str, Any]:
                harness = support.make_harness(root / f"mixed-{mode}", lazy=lazy)
                cached = support.make_request(
                    f"{req_prefix}-mixed-cached-{mode}",
                    num_blocks=2,
                    token_seed=seed_offset + 70000,
                )
                support.populate_cache(harness, cached, 2)
                _loading, load_transfer, _meta = support.start_load(
                    harness, cached, f"{req_prefix}-mixed-load-{mode}"
                )
                storing = support.make_request(
                    f"{req_prefix}-mixed-store-{mode}",
                    num_blocks=1,
                    token_seed=seed_offset + 80000,
                )
                store_transfer = support.start_store(harness, storing, 1)
                reset_0 = support.reset(harness)
                support.complete_transfer(harness, load_transfer)
                reset_1 = support.reset(harness)
                support.complete_transfer(harness, store_transfer)
                reset_2 = support.reset(harness)
                cached_hit = support.observed_hit(harness, cached, "mixed-old-load")[0]
                storing_hit = support.observed_hit(harness, storing, "mixed-old-store")[0]
                return {
                    "reset_0": reset_0,
                    "reset_1": reset_1,
                    "reset_2": reset_2,
                    "cached_old_hit": int(cached_hit),
                    "storing_old_hit": int(storing_hit),
                }

            cases[name] = _safe_case(_case_mixed)

        # 9. Repeated reset cycles do not exhaust block pools (2 cases)
        for lazy in (False, True):
            mode = "lazy" if lazy else "eager"
            name = f"repeated_cycles_{mode}"

            def _case_cycles(lazy: bool = lazy, mode: str = mode) -> dict[str, Any]:
                harness = support.make_harness(
                    root / f"cycles-{mode}",
                    lazy=lazy,
                    num_cpu_blocks=12,
                    num_gpu_blocks=24,
                )
                cycle_obs: list[dict[str, Any]] = []
                for cycle in range(5):
                    source = support.make_request(
                        f"{req_prefix}-cycle-{mode}-{cycle}",
                        num_blocks=2,
                        token_seed=seed_offset + 100000 + cycle * 1000,
                    )
                    transfer = support.start_store(harness, source, 2)
                    reset_before = support.reset(harness)
                    support.complete_transfer(harness, transfer)
                    reset_after = support.reset(harness)
                    old_hit = support.observed_hit(harness, source, f"cycle-old-{cycle}")[0]
                    cycle_obs.append(
                        {
                            "reset_before": reset_before,
                            "reset_after": reset_after,
                            "old_hit_tokens": int(old_hit),
                        }
                    )
                fresh = _probe_fresh_store(support, harness, seed_offset + 120000)
                return {
                    "cycles": cycle_obs,
                    "fresh": fresh,
                }

            cases[name] = _safe_case(_case_cycles)

        # 10. Final request transfer keeps engine polling (4 cases)
        for lazy in (False, True):
            mode = "lazy" if lazy else "eager"
            for kind in ("store", "load"):
                name = f"liveness_{kind}_{mode}"

                def _case_liveness(lazy: bool = lazy, kind: str = kind, mode: str = mode) -> dict[str, Any]:
                    harness = support.make_harness(
                        root / f"liveness-{kind}-{mode}",
                        lazy=lazy,
                        num_cpu_blocks=12,
                        num_gpu_blocks=20,
                    )
                    source = support.make_request(
                        f"{req_prefix}-liveness-{kind}-{mode}",
                        num_blocks=2,
                        token_seed=seed_offset + 130000,
                    )
                    if kind == "store":
                        transfer = support.start_store(harness, source, 2)
                    else:
                        support.populate_cache(harness, source, 2)
                        _loading, transfer, _meta = support.start_load(
                            harness, source, f"{req_prefix}-liveness-load-{mode}"
                        )
                    reset_before = support.reset(harness)
                    pending_push_before = bool(harness.connector.has_pending_push_work())
                    has_requests_before = bool(harness.scheduler.has_requests())
                    support.complete_transfer(harness, transfer)
                    pending_push_after = bool(harness.connector.has_pending_push_work())
                    has_requests_after = bool(harness.scheduler.has_requests())
                    reset_after = support.reset(harness)
                    old_hit = support.observed_hit(harness, source, f"liveness-old-{kind}-{mode}")[0]
                    return {
                        "reset_before": reset_before,
                        "pending_push_before": pending_push_before,
                        "has_requests_before": has_requests_before,
                        "pending_push_after": pending_push_after,
                        "has_requests_after": has_requests_after,
                        "reset_after": reset_after,
                        "old_hit_tokens": int(old_hit),
                    }

                cases[name] = _safe_case(_case_liveness)

    return cases


def _complete_via_process(
    commands: Any,
    completions: Any,
    support: Any,
    harness: Any,
    token_name: str,
    transfer: Any,
) -> dict[str, Any]:
    pending_push = bool(harness.connector.has_pending_push_work())
    has_requests = bool(harness.scheduler.has_requests())
    commands.put({"name": token_name, "delay": 0.05})
    echoed = completions.get(timeout=10)
    support.complete_transfer(harness, transfer)
    return {
        "pending_push": pending_push,
        "has_requests": has_requests,
        "echoed": echoed,
    }


def _run_lifecycle_mode(
    support: Any,
    lazy: bool,
    model_dir: Path,
    commands: Any,
    completions: Any,
    seed_offset: int,
    req_prefix: str,
    token_prefix: str,
) -> dict[str, Any]:
    mode = "lazy" if lazy else "eager"
    harness = support.make_harness(model_dir, lazy=lazy)
    old_store = support.make_request(
        f"{req_prefix}-e2e-old-store-{mode}",
        num_blocks=3,
        token_seed=seed_offset + 130000,
    )
    store_transfer = support.start_store(harness, old_store, 3)
    reset_store_before = support.reset(harness)
    store_gpu_res = _probe_pool_reservation(harness.gpu_pool, store_transfer.gpu_block_ids)
    store_cpu_res = _probe_pool_reservation(harness.cpu_pool, store_transfer.cpu_block_ids)
    step_store = _complete_via_process(
        commands, completions, support, harness, f"{token_prefix}-{mode}-store", store_transfer
    )
    reset_store_after = support.reset(harness)
    old_store_hit = support.observed_hit(harness, old_store, "e2e-old-store")[0]

    fresh = support.make_request(
        f"{req_prefix}-e2e-fresh-{mode}",
        num_blocks=2,
        token_seed=seed_offset + 140000,
    )
    fresh_store = support.start_store(harness, fresh, 2)
    step_fresh = _complete_via_process(
        commands, completions, support, harness, f"{token_prefix}-{mode}-fresh-store", fresh_store
    )
    fresh_hit = support.observed_hit(harness, fresh, "e2e-fresh-hit")[0]

    _loading, load_transfer, _meta = support.start_load(
        harness, fresh, f"{req_prefix}-e2e-loading-{mode}"
    )
    late_store = support.make_request(
        f"{req_prefix}-e2e-late-store-{mode}",
        num_blocks=1,
        token_seed=seed_offset + 150000,
    )
    late_store_transfer = support.start_store(harness, late_store, 1)
    reset_overlap_0 = support.reset(harness)
    overlap_gpu_res = _probe_pool_reservation(
        harness.gpu_pool,
        (*load_transfer.gpu_block_ids, *late_store_transfer.gpu_block_ids),
    )
    overlap_cpu_res = _probe_pool_reservation(
        harness.cpu_pool,
        (*load_transfer.cpu_block_ids, *late_store_transfer.cpu_block_ids),
    )
    step_load = _complete_via_process(
        commands, completions, support, harness, f"{token_prefix}-{mode}-load", load_transfer
    )
    reset_overlap_1 = support.reset(harness)
    step_late_store = _complete_via_process(
        commands, completions, support, harness, f"{token_prefix}-{mode}-late-store", late_store_transfer
    )
    reset_overlap_2 = support.reset(harness)
    old_load_hit = support.observed_hit(harness, fresh, "e2e-old-load")[0]
    old_late_store_hit = support.observed_hit(harness, late_store, "e2e-late-store")[0]
    post_reset_fresh = _probe_fresh_store(
        support, harness, seed_offset + (160000 if lazy else 170000)
    )
    return {
        "reset_store_before": reset_store_before,
        "store_gpu_reservation": store_gpu_res,
        "store_cpu_reservation": store_cpu_res,
        "step_store": step_store,
        "reset_store_after": reset_store_after,
        "old_store_hit": int(old_store_hit),
        "step_fresh": step_fresh,
        "fresh_hit": int(fresh_hit),
        "reset_overlap_0": reset_overlap_0,
        "overlap_gpu_reservation": overlap_gpu_res,
        "overlap_cpu_reservation": overlap_cpu_res,
        "step_load": step_load,
        "reset_overlap_1": reset_overlap_1,
        "step_late_store": step_late_store,
        "reset_overlap_2": reset_overlap_2,
        "old_load_hit": int(old_load_hit),
        "old_late_store_hit": int(old_late_store_hit),
        "post_reset_fresh": post_reset_fresh,
    }


def _run_lifecycle(
    support: Any,
    seed_offset: int,
    req_prefix: str,
    token_prefix: str,
) -> dict[str, Any]:
    context = mp.get_context("spawn")
    commands = context.Queue()
    completions = context.Queue()
    worker = context.Process(
        target=mp_helper.completion_worker,
        args=(commands, completions),
        daemon=True,
    )
    worker.start()
    try:
        worker_pid = worker.pid
        active_children_count = len(mp.active_children())
        with tempfile.TemporaryDirectory(prefix="offload-lifecycle-") as temp_dir:
            root = Path(temp_dir)
            eager = _safe_case(
                lambda: _run_lifecycle_mode(
                    support, False, root / "eager", commands, completions,
                    seed_offset, req_prefix, token_prefix,
                )
            )
            lazy = _safe_case(
                lambda: _run_lifecycle_mode(
                    support, True, root / "lazy", commands, completions,
                    seed_offset, req_prefix, token_prefix,
                )
            )
        return {
            "worker_pid_nonzero": bool(worker_pid),
            "active_children_count": active_children_count,
            "modes": {
                "eager": eager,
                "lazy": lazy,
            },
        }
    finally:
        commands.put(None)
        worker.join(timeout=10)
        if worker.is_alive():
            worker.terminate()
            worker.join(timeout=5)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-fd", required=True, type=int)
    args = parser.parse_args(argv)

    # Ensure spawned multiprocessing children never inherit the parent result pipe.
    os.set_inheritable(args.output_fd, False)

    payload = json.loads(args.input.read_text(encoding="utf-8"))
    run_nonce = str(payload["run_nonce"])
    mode = str(payload["mode"])
    snapshot_dir = Path(payload["snapshot_dir"]).resolve()
    seed_offset = int(payload["seed_offset"])
    req_prefix = str(payload["req_prefix"])
    token_prefix = str(payload.get("token_prefix", "tok"))

    _isolate_snapshot_imports(snapshot_dir)

    import vllm
    import verifier_support

    vllm_file = Path(vllm.__file__).resolve()
    if not vllm_file.is_relative_to(snapshot_dir):
        raise RuntimeError(
            f"candidate vllm loaded outside snapshot: {vllm_file} not in {snapshot_dir}"
        )

    out: dict[str, Any] = {
        "run_nonce": run_nonce,
        "mode": mode,
        "uid": os.getuid(),
        "euid": os.geteuid(),
        "gid": os.getgid(),
        "egid": os.getegid(),
        "vllm_file": str(vllm_file),
    }
    if mode == "suite":
        out["cases"] = _run_suite(verifier_support, seed_offset, req_prefix)
    elif mode == "lifecycle":
        out["lifecycle"] = _run_lifecycle(verifier_support, seed_offset, req_prefix, token_prefix)
    else:
        raise ValueError(f"unsupported worker mode: {mode!r}")

    verifier_pipe.write_observation_fd(args.output_fd, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
