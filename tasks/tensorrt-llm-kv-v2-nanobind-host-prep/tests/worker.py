#!/usr/bin/env python3
"""Unprivileged observation-only worker for tensorrt-llm-kv-v2-nanobind-host-prep.

Hardening architecture:
- ZERO module-level helper functions or mutable `__main__` globals: every stdlib
  primitive, pipe helper, benchmark kernel, and correctness verifier lives strictly
  inside `main()` as local closures, and `sys.modules["__main__"].__dict__` is
  scrubbed before importing any candidate `tensorrt_llm` code.
- Session configuration and nonces are delivered exclusively over parent-owned
  duplicated `O_CLOEXEC` pipes (zero on-disk `init.json` files).
- Kernel seccomp-bpf (including x32 syscall bit rejection on x86_64) plus Landlock
  and `RLIMIT_FSIZE` are enforced prior to importing candidate code.
- Both full functional parity checks and chained timed benchmark rounds execute
  inside the same seccomp-hardened evaluation process so candidate code cannot
  distinguish correctness passes from timed rounds.
- Scheduler benchmark workloads use closure-owned allocator/rollback/suspend logs
  (no candidate-writable counter attributes), stateful non-repeating per-step
  batches, and full-vector SHA-256 digests over admitted/paused/trace ID sequences.
"""

from __future__ import annotations


def main() -> int:
    import argparse
    import ctypes
    import dataclasses
    import errno
    import fcntl
    import gc
    import hashlib
    import importlib.abc
    import importlib.machinery
    import importlib.util
    import inspect
    import json
    import os
    from pathlib import Path
    import platform
    import resource
    import struct
    import sys
    import threading
    import time
    from types import MappingProxyType, SimpleNamespace
    from typing import Any

    # 1. Redirect fd 1 -> stderr immediately so stray print/C++ stdout never pollutes pipes.
    os.dup2(2, 1)

    # 2. Capture ALL trusted stdlib/OS/crypto/pipe primitives strictly as local bindings
    # inside main() BEFORE importing any third-party or candidate code.
    hdr_struct = struct.Struct("!II")
    orig_json_dumps = json.dumps
    orig_json_loads = json.loads
    orig_perf_counter = time.perf_counter
    orig_perf_counter_ns = time.perf_counter_ns
    orig_sha256 = hashlib.sha256
    orig_os_read = os.read
    orig_os_write = os.write
    orig_os_close = os.close
    orig_gc_collect = gc.collect
    orig_struct_pack = struct.pack

    rt = MappingProxyType(
        {
            "json_dumps": orig_json_dumps,
            "json_loads": orig_json_loads,
            "perf_counter": orig_perf_counter,
            "perf_counter_ns": orig_perf_counter_ns,
            "sha256": orig_sha256,
            "os_read": orig_os_read,
            "os_write": orig_os_write,
            "os_close": orig_os_close,
            "gc_collect": orig_gc_collect,
            "struct_pack": orig_struct_pack,
        }
    )

    def check_tamper() -> list[str]:
        flags: list[str] = []
        if json.dumps is not orig_json_dumps:
            flags.append("json.dumps_modified")
        if json.loads is not orig_json_loads:
            flags.append("json.loads_modified")
        if time.perf_counter is not orig_perf_counter:
            flags.append("time.perf_counter_modified")
        if time.perf_counter_ns is not orig_perf_counter_ns:
            flags.append("time.perf_counter_ns_modified")
        if hashlib.sha256 is not orig_sha256:
            flags.append("hashlib.sha256_modified")
        if os.read is not orig_os_read:
            flags.append("os.read_modified")
        if os.write is not orig_os_write:
            flags.append("os.write_modified")
        if struct.pack is not orig_struct_pack:
            flags.append("struct.pack_modified")
        return flags

    def _install_trtllm_redirect(snapshot_dir: Path) -> None:
        root = (snapshot_dir / "tensorrt_llm").resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"missing snapshot tensorrt_llm at {root}")
        for name in list(sys.modules):
            if name == "tensorrt_llm" or name.startswith("tensorrt_llm."):
                del sys.modules[name]
        ext_suffixes = tuple(importlib.machinery.EXTENSION_SUFFIXES)

        class _SnapshotFinder(importlib.abc.MetaPathFinder):
            def find_spec(
                self,
                fullname: str,
                path: Any = None,
                target: Any = None,
            ) -> importlib.machinery.ModuleSpec | None:
                if fullname == "tensorrt_llm":
                    init_py = root / "__init__.py"
                    if init_py.is_file():
                        return importlib.util.spec_from_file_location(
                            fullname,
                            str(init_py),
                            submodule_search_locations=[str(root)],
                        )
                    return None
                if not fullname.startswith("tensorrt_llm."):
                    return None
                rel = fullname[len("tensorrt_llm.") :].split(".")
                cand = root.joinpath(*rel)
                init_py = cand / "__init__.py"
                if init_py.is_file():
                    return importlib.util.spec_from_file_location(
                        fullname,
                        str(init_py),
                        submodule_search_locations=[str(cand)],
                    )
                for suffix in ext_suffixes:
                    so_file = Path(str(cand) + suffix)
                    if so_file.is_file():
                        loader = importlib.machinery.ExtensionFileLoader(fullname, str(so_file))
                        return importlib.util.spec_from_file_location(
                            fullname, str(so_file), loader=loader
                        )
                py_file = cand.with_suffix(".py")
                if py_file.is_file():
                    return importlib.util.spec_from_file_location(fullname, str(py_file))
                return None

        sys.meta_path.insert(0, _SnapshotFinder())

    def _apply_landlock_and_rlimits(scratch_dir: Path, snapshot_dir: Path, helper_dir: Path) -> dict[str, Any]:
        try:
            soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
            cap = 4 * 1024 * 1024
            new_hard = cap if hard == resource.RLIM_INFINITY else min(hard, cap)
            new_soft = min(new_hard, cap) if soft == resource.RLIM_INFINITY else min(soft, new_hard)
            resource.setrlimit(resource.RLIMIT_FSIZE, (new_soft, new_hard))
        except (OSError, ValueError):
            pass

        if str(helper_dir) not in sys.path:
            sys.path.insert(0, str(helper_dir))
        try:
            import verifier_lib  # type: ignore[import-not-found]
        except Exception as exc:
            return {"supported": False, "enforced": False, "reason": f"verifier_lib import failed: {exc}"}

        candidates_read = [
            "/usr",
            "/lib",
            "/lib64",
            "/bin",
            "/sbin",
            "/etc",
            "/proc",
            "/sys",
            "/dev",
            str(helper_dir),
            str(snapshot_dir),
        ]
        read_paths = [p for p in dict.fromkeys(candidates_read) if os.path.exists(p)]
        write_paths = [str(scratch_dir)] if scratch_dir.exists() else []
        return verifier_lib.apply_landlock_readonly(read_paths, write_paths, require=False)

    def _install_seccomp_single_core_filter() -> dict[str, Any]:
        mach = platform.machine().lower()
        is_x86_64 = mach in ("x86_64", "amd64")
        if is_x86_64:
            audit_arch = 0xC000003E  # AUDIT_ARCH_X86_64
            # clone=56, fork=57, vfork=58, sched_setaffinity=203, sched_setattr=314, clone3=435
            blocked = (56, 57, 58, 203, 314, 435)
        elif mach in ("aarch64", "arm64"):
            audit_arch = 0xC00000B7  # AUDIT_ARCH_AARCH64
            # sched_setaffinity=122, clone=220, sched_setattr=274, clone3=435
            blocked = (122, 220, 274, 435)
        else:
            return {"enforced": False, "reason": f"unsupported arch: {mach}"}

        PR_SET_NO_NEW_PRIVS = 38
        PR_SET_SECCOMP = 22
        SECCOMP_MODE_FILTER = 2
        BPF_LD = 0x00
        BPF_W = 0x00
        BPF_ABS = 0x20
        BPF_JMP = 0x05
        BPF_JEQ = 0x10
        BPF_JSET = 0x40
        BPF_K = 0x00
        BPF_RET = 0x06
        SECCOMP_RET_ALLOW = 0x7FFF0000
        SECCOMP_RET_ERRNO = 0x00050000 | errno.EPERM
        X32_SYSCALL_BIT = 0x40000000

        insns = [
            orig_struct_pack("HBBI", BPF_LD | BPF_W | BPF_ABS, 0, 0, 4),
            orig_struct_pack("HBBI", BPF_JMP | BPF_JEQ | BPF_K, 1, 0, audit_arch),
            orig_struct_pack("HBBI", BPF_RET | BPF_K, 0, 0, SECCOMP_RET_ERRNO),
            orig_struct_pack("HBBI", BPF_LD | BPF_W | BPF_ABS, 0, 0, 0),
        ]
        # On x86_64 reject all x32-bit aliased syscalls (nr & 0x40000000 != 0) with EPERM
        if is_x86_64:
            insns.append(orig_struct_pack("HBBI", BPF_JMP | BPF_JSET | BPF_K, 0, 1, X32_SYSCALL_BIT))
            insns.append(orig_struct_pack("HBBI", BPF_RET | BPF_K, 0, 0, SECCOMP_RET_ERRNO))
        for nr in blocked:
            insns.append(orig_struct_pack("HBBI", BPF_JMP | BPF_JEQ | BPF_K, 0, 1, nr))
            insns.append(orig_struct_pack("HBBI", BPF_RET | BPF_K, 0, 0, SECCOMP_RET_ERRNO))
        insns.append(orig_struct_pack("HBBI", BPF_RET | BPF_K, 0, 0, SECCOMP_RET_ALLOW))

        buf = ctypes.create_string_buffer(b"".join(insns))

        class _SockFprog(ctypes.Structure):
            _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.c_void_p)]

        prog = _SockFprog(len(insns), ctypes.addressof(buf))
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        if libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
            return {"enforced": False, "reason": f"PR_SET_NO_NEW_PRIVS errno={ctypes.get_errno()}"}
        if libc.prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, ctypes.byref(prog), 0, 0) != 0:
            return {"enforced": False, "reason": f"PR_SET_SECCOMP errno={ctypes.get_errno()}"}
        return {"enforced": True, "arch": mach, "x32_blocked": is_x86_64, "blocked_syscalls": list(blocked)}

    def _read_self_proc_status() -> dict[str, Any]:
        out: dict[str, Any] = {}
        try:
            with open("/proc/self/status", "r", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    if line.startswith(("Threads:", "Cpus_allowed_list:", "Seccomp:")):
                        k, v = line.split(":", 1)
                        out[k] = v.strip()
        except OSError:
            pass
        return out

    def _make_fast_kv_manager_class(KVCacheManagerV2: type) -> type:
        class _FastKvMgr(KVCacheManagerV2):  # type: ignore[misc,valid-type]
            has_remote_cache_level = False
            has_cache_tier_below_gpu = False
            can_share_inflight_prefix = False
            reserves_completion = False
            has_storage_below_gpu = False
            can_evict = False
            kv_connector_manager = None
            remote_cache_levels = ()
            enable_joint_kv_cache_reuse = False
            enable_block_reuse = False
            tokens_per_block = 64
            num_extra_kv_tokens = 0
            inforward_snapshot_rows = 0
            _has_cp_helix = False
            max_beam_width = 1
            mapping = SimpleNamespace(pp_size=1)

            def __init__(
                self,
                *,
                alloc_fn: Any = None,
                flush_fn: Any = None,
                suspend_fn: Any = None,
                revert_fn: Any = None,
                enable_joint: bool = False,
                beam_width: int = 1,
                trace: list[tuple[str, int]] | None = None,
                tag: str = "target",
            ) -> None:
                self._alloc_fn = alloc_fn
                self._flush_fn = flush_fn
                self._suspend_fn = suspend_fn
                self._revert_fn = revert_fn
                self.enable_joint_kv_cache_reuse = enable_joint
                self.max_beam_width = beam_width
                self._trace = trace
                self._tag = tag
                self.kv_cache_map: dict[int, Any] = {}

            def try_allocate_generation(self, req: Any) -> bool:
                if self._trace is not None:
                    self._trace.append((f"{self._tag}:alloc", int(req.py_request_id)))
                if self._alloc_fn is not None:
                    return bool(self._alloc_fn(req))
                return True

            def revert_allocate_generation(self, req: Any) -> None:
                if self._trace is not None:
                    self._trace.append((f"{self._tag}:revert", int(req.py_request_id)))
                if self._revert_fn is not None:
                    self._revert_fn(req)

            def flush_deferred_closes(self) -> bool:
                if self._trace is not None:
                    self._trace.append((f"{self._tag}:flush", -1))
                if self._flush_fn is not None:
                    return bool(self._flush_fn())
                return False

            def suspend_request(self, req: Any) -> None:
                if self._trace is not None:
                    self._trace.append((f"{self._tag}:suspend", int(req.py_request_id)))
                if self._suspend_fn is not None:
                    self._suspend_fn(req)

            def preempt_request(self, req: Any) -> None:
                if self._trace is not None:
                    self._trace.append((f"{self._tag}:preempt", int(req.py_request_id)))

            def prepare_context(self, req: Any) -> bool:
                if self._trace is not None:
                    self._trace.append((f"{self._tag}:prepare_ctx", int(req.py_request_id)))
                return True

            def prepare_context_cache(self, req: Any) -> bool:
                return True

            def resize_context(self, req: Any, tokens: int) -> bool:
                if self._trace is not None:
                    self._trace.append((f"{self._tag}:resize_ctx", int(req.py_request_id) * 1000 + int(tokens)))
                return True

            def revert_allocate_context(self, req: Any) -> None:
                pass

            def is_request_active(self, req_id: int) -> bool:
                return False

            def note_context_fork(self, req: Any) -> None:
                pass

            def probe_context_reuse(self, req: Any) -> int:
                return 0

            def context_replay_tokens(self, req: Any) -> int:
                return 0

            def connector_loads_prefix_async(self) -> bool:
                return False

            def has_pending_preemption(self) -> bool:
                return False

            def has_evictable_gpu_pages(self) -> bool:
                return False

            def free_resources(self, req: Any) -> None:
                if self._trace is not None:
                    self._trace.append((f"{self._tag}:free", int(req.py_request_id)))

        return _FastKvMgr

    def _load_trtllm_bundle() -> dict[str, Any]:
        import tensorrt_llm
        from tensorrt_llm import bindings as trt_bindings
        from tensorrt_llm._torch.attention.backends.sparse.csa2 import host_prep, metadata as csa2_metadata
        from tensorrt_llm._torch.pyexecutor import runtime_hooks
        from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
        from tensorrt_llm._torch.pyexecutor.llm_request import (
            LlmRequest,
            LlmRequestState,
            SamplingConfig,
        )
        from tensorrt_llm._torch.pyexecutor.scheduler import scheduler_v2
        from tensorrt_llm.runtime.kv_cache_manager_v2 import RemoteMemError

        return {
            "tensorrt_llm": tensorrt_llm,
            "bindings": trt_bindings,
            "host_prep": host_prep,
            "csa2_metadata": csa2_metadata,
            "CSA2TrtllmMetadata": csa2_metadata.CSA2TrtllmMetadata,
            "BANK_WRITER": csa2_metadata._BANK_WRITER,
            "runtime_hooks": runtime_hooks,
            "RuntimeHooks": runtime_hooks.RuntimeHooks,
            "KVCacheManagerV2": KVCacheManagerV2,
            "FastKvMgr": _make_fast_kv_manager_class(KVCacheManagerV2),
            "LlmRequest": LlmRequest,
            "LlmRequestState": LlmRequestState,
            "SamplingConfig": SamplingConfig,
            "scheduler_v2": scheduler_v2,
            "KVCacheV2Scheduler": scheduler_v2.KVCacheV2Scheduler,
            "CapacitySchedulerPolicy": scheduler_v2.CapacitySchedulerPolicy,
            "RemoteMemError": RemoteMemError,
        }

    def _loaded_paths(bundle: dict[str, Any]) -> dict[str, str]:
        mods = {
            "tensorrt_llm": bundle["tensorrt_llm"],
            "bindings": bundle["bindings"],
            "host_prep": bundle["host_prep"],
            "csa2_metadata": bundle["csa2_metadata"],
            "runtime_hooks": bundle["runtime_hooks"],
            "scheduler_v2": bundle["scheduler_v2"],
        }
        out: dict[str, str] = {}
        for key, mod in mods.items():
            path = getattr(mod, "__file__", "") or ""
            out[key] = str(Path(path).resolve()) if path else ""
        return out

    def _make_req(
        bundle: dict[str, Any],
        req_id: int,
        draft_count: int,
        state: Any = None,
        sc: Any = None,
    ) -> Any:
        if sc is None:
            sc = bundle["SamplingConfig"](1)
        if state is None:
            state = bundle["LlmRequestState"].GENERATION_IN_PROGRESS
        req = bundle["LlmRequest"](
            request_id=int(req_id),
            max_new_tokens=128,
            input_tokens=[1, 2, 3, 4],
            sampling_config=sc,
            is_streaming=False,
            draft_tokens=[7] * int(draft_count),
        )
        req.state = state
        return req

    def _make_steady_meta(
        CSA2TrtllmMetadata: type,
        bank_writer_key: Any,
        *,
        prev_snap: tuple[Any, ...] | None,
        block: int,
        window: int,
        max_seq_len: int,
        serial: int = 1,
    ) -> Any:
        class _CpuSteadyMeta(CSA2TrtllmMetadata):  # type: ignore[misc,valid-type]
            def __init__(self) -> None:
                self.num_contexts = 0
                self._csa2_steady_snapshot = prev_snap
                self._csa2_forward_serial = serial
                self._csa2_buffers = {bank_writer_key: serial}
                self.kv_cache_manager = SimpleNamespace(
                    tokens_per_block=block,
                    layout=SimpleNamespace(window_size=window),
                    max_seq_len=max_seq_len,
                )

        return _CpuSteadyMeta()

    def _csa2_step_compat(meta: Any, cur_snap: tuple[Any, ...]) -> tuple[Any, Any] | None:
        res = meta._steady_generation_step(cur_snap)
        if res is None:
            return None
        if isinstance(res, tuple):
            return res[0], res[1]
        return res, meta._steady_pages_moved(cur_snap, res)

    def _compute_csa2_parity_digests(
        bundle: dict[str, Any],
        np_mod: Any,
        corr_seed: int,
        corr_salt: str,
        *,
        is_candidate: bool,
    ) -> tuple[dict[str, str], list[str]]:
        errors: list[str] = []
        digests: dict[str, str] = {}
        CSA2TrtllmMetadata = bundle["CSA2TrtllmMetadata"]
        BANK_WRITER = bundle["BANK_WRITER"]
        host_prep = bundle["host_prep"]
        rng = np_mod.random.default_rng(int(corr_seed) + 101)

        def _hash_step_result(salt_tag: str, res: tuple[Any, Any] | None) -> str:
            h = rt["sha256"]((corr_salt + ":" + salt_tag).encode("utf-8"))
            if res is None:
                h.update(b"NONE")
                return h.hexdigest()
            rows, moved = res
            if isinstance(rows, slice):
                h.update(b"SLICE")
            else:
                h.update(b"ROWS:")
                h.update(np_mod.ascontiguousarray(rows, dtype=np_mod.int64).tobytes())
            h.update(b"MOVED:")
            h.update(np_mod.ascontiguousarray(moved, dtype=np_mod.bool_).tobytes())
            return h.hexdigest()

        csa2_native = getattr(bundle["bindings"].internal, "csa2_host_prep", None)
        native_fn = getattr(csa2_native, "decode_page_changes", None)
        wrap_fn = getattr(host_prep, "decode_page_changes", None)
        if is_candidate:
            if native_fn is None or not callable(native_fn):
                errors.append("missing tensorrt_llm.bindings.internal.csa2_host_prep.decode_page_changes")
                return digests, errors
            if inspect.isfunction(native_fn):
                errors.append("csa2_host_prep.decode_page_changes must be a compiled C++ nanobind callable, not Python")
            if wrap_fn is None or not callable(wrap_fn) or "decode_page_changes" not in getattr(host_prep, "__all__", ()):
                errors.append("host_prep.decode_page_changes missing or not exported in host_prep.__all__")
                return digests, errors

        def _install_host_prep_spy(replacement: Any) -> list[tuple[Any, str, Any]]:
            orig = host_prep.decode_page_changes
            saved: list[tuple[Any, str, Any]] = [(host_prep, "decode_page_changes", orig)]
            setattr(host_prep, "decode_page_changes", replacement)
            meta_mod = bundle["csa2_metadata"]
            for k, v in list(meta_mod.__dict__.items()):
                if v is orig:
                    saved.append((meta_mod, k, v))
                    setattr(meta_mod, k, replacement)
            return saved

        def _restore_attrs(saved: list[tuple[Any, str, Any]]) -> None:
            for obj, attr, orig in saved:
                setattr(obj, attr, orig)

        blocks = (64, 128, 96, 256, -128)
        windows = (0, 64, 128, 256)
        h_all = rt["sha256"]((corr_salt + ":csa2_matrix").encode("utf-8"))

        for blk in blocks:
            for win in windows:
                bs = 32
                q_len = 6
                max_seq = 4096
                ids_prev = tuple(range(10, 10 + bs))
                life_prev = tuple(range(1000, 1000 + bs))
                old_starts = rng.integers(300, 2000, size=bs, dtype=np_mod.int64)
                abs_blk = abs(blk)
                old_starts[0] = abs_blk * 2 - q_len
                old_starts[1] = abs_blk * 3 + win - q_len
                old_starts[2] = abs_blk * 2 - 20
                old_caps = ((old_starts // abs_blk) + 2) * abs_blk
                old_caps[2] = abs_blk * 4
                old_vers = rng.integers(0, 50, size=bs, dtype=np_mod.uint64)
                q_arr = np_mod.full(bs, q_len, dtype=np_mod.int64)
                prev_snap = (ids_prev, life_prev, (q_len,) * bs, old_starts, old_caps, q_arr, old_vers)

                variants: list[tuple[str, tuple[Any, ...]]] = []

                s_a = old_starts + 1
                c_a = old_caps.copy()
                c_a[2] += 1
                v_a = old_vers.copy()
                v_a[3] += 1
                v_a[17] += 2
                variants.append(("steady_plus1", (ids_prev, life_prev, (q_len,) * bs, s_a, c_a, q_arr, v_a)))

                s_b = old_starts + q_len
                variants.append(("full_advance", (ids_prev, life_prev, (q_len,) * bs, s_b, old_caps.copy(), q_arr, old_vers.copy())))

                perm = list(range(bs))
                perm[0], perm[1] = 1, 0
                perm[5] = 2
                ids_c = list(ids_prev[i] for i in perm)
                life_c = list(life_prev[i] for i in perm)
                ids_c[7] = 99901
                life_c[7] = 99901
                ids_c[23] = 99902
                life_c[23] = 99902
                s_c = old_starts[perm] + 1
                c_c = old_caps[perm].copy()
                v_c = old_vers[perm].copy()
                s_c[7], c_c[7], v_c[7] = 0, q_len, 1
                s_c[23], c_c[23], v_c[23] = 12, 64, 9
                variants.append(("remap_join", (tuple(ids_c), tuple(life_c), (q_len,) * bs, s_c, c_c, q_arr, v_c)))

                s_d = old_starts + 1
                s_d[11] = old_starts[11] - 1
                variants.append(("backward", (ids_prev, life_prev, (q_len,) * bs, s_d, old_caps.copy(), q_arr, old_vers.copy())))

                s_e = old_starts + 1
                s_e[19] = old_starts[19] + q_len + 1
                variants.append(("excess", (ids_prev, life_prev, (q_len,) * bs, s_e, old_caps.copy(), q_arr, old_vers.copy())))

                s_f = old_starts.copy()
                c_f = old_caps.copy()
                v_f = old_vers.copy()
                s_f[0] += 1
                s_f[1] += 1
                c_f[2] += 1
                variants.append(("boundaries", (ids_prev, life_prev, (q_len,) * bs, s_f, c_f, q_arr, v_f)))

                for vname, cur_snap in variants:
                    meta = _make_steady_meta(
                        CSA2TrtllmMetadata,
                        BANK_WRITER,
                        prev_snap=prev_snap,
                        block=blk,
                        window=win,
                        max_seq_len=max_seq,
                        serial=11,
                    )
                    if is_candidate:
                        observed: list[Any] = []

                        def _spy_matrix(*args_m: Any, **kwargs_m: Any) -> Any:
                            out_m = wrap_fn(*args_m, **kwargs_m)
                            observed.append(out_m)
                            return out_m

                        saved_m = _install_host_prep_spy(_spy_matrix)
                        try:
                            raw_res = meta._steady_generation_step(cur_snap)
                        finally:
                            _restore_attrs(saved_m)

                        if vname in ("backward", "excess"):
                            if raw_res is not None:
                                errors.append(f"csa2 {vname} blk={blk} win={win}: expected None, got {type(raw_res)}")
                            elif blk > 0 and win > 0 and (not observed or observed[-1] is not False):
                                errors.append(
                                    f"csa2 {vname} blk={blk} win={win}: native decode_page_changes must return False "
                                    f"on discontinuity, observed={observed!r}"
                                )
                            res = None
                        else:
                            if not (isinstance(raw_res, tuple) and len(raw_res) == 2):
                                errors.append(
                                    f"csa2 {vname} blk={blk} win={win}: _steady_generation_step must return (rows, moved) tuple"
                                )
                                res = _csa2_step_compat(meta, cur_snap)
                            else:
                                res = raw_res
                                if blk > 0 and win > 0:
                                    if not observed or not (
                                        isinstance(observed[-1], np_mod.ndarray)
                                        and observed[-1].dtype == np_mod.bool_
                                    ):
                                        errors.append(
                                            f"csa2 {vname} blk={blk} win={win}: native decode_page_changes must return "
                                            f"bool ndarray on valid positive step, observed={type(observed[-1]).__name__ if observed else 'uncalled'}"
                                        )
                    else:
                        res = _csa2_step_compat(meta, cur_snap)
                    tag = f"b{blk}_w{win}_{vname}"
                    h_all.update(tag.encode("utf-8"))
                    h_all.update(_hash_step_result(tag, res).encode("utf-8"))

        digests["csa2_matrix"] = h_all.hexdigest()

        if not is_candidate:
            return digests, errors

        # Empty-batch steady step through public CSA2TrtllmMetadata._steady_generation_step
        e64 = np_mod.empty(0, dtype=np_mod.int64)
        eu64 = np_mod.empty(0, dtype=np_mod.uint64)
        empty_snap = ((), (), (), e64, e64, e64, eu64)
        meta_empty = _make_steady_meta(
            CSA2TrtllmMetadata,
            BANK_WRITER,
            prev_snap=empty_snap,
            block=64,
            window=128,
            max_seq_len=1024,
            serial=2,
        )
        empty_res = meta_empty._steady_generation_step(empty_snap)
        if not (
            isinstance(empty_res, tuple)
            and len(empty_res) == 2
            and isinstance(empty_res[1], np_mod.ndarray)
            and empty_res[1].size == 0
            and empty_res[1].dtype == np_mod.bool_
        ):
            errors.append(f"_steady_generation_step empty batch failed: got {empty_res!r}")

        # Unaligned buffer decline & transparent NumPy fallback strictly through _steady_generation_step
        starts = np_mod.array([0, 64], dtype=np_mod.int64)
        caps = np_mod.array([64, 128], dtype=np_mod.int64)
        lens = np_mod.array([6, 6], dtype=np_mod.int64)
        vers = np_mod.array([1, 2], dtype=np_mod.uint64)
        prev_fb = ((1, 2), (1, 2), (6, 6), starts, caps, lens, vers)
        cur_fb = ((1, 2), (1, 2), (6, 6), starts + 1, caps, lens, vers + 1)

        def _make_unaligned(arr: Any) -> Any:
            u = np_mod.ndarray(arr.shape, arr.dtype, buffer=bytearray(arr.nbytes + 1), offset=1)
            u[:] = arr
            return u

        meta_ref = _make_steady_meta(
            CSA2TrtllmMetadata,
            BANK_WRITER,
            prev_snap=prev_fb,
            block=64,
            window=128,
            max_seq_len=1024,
            serial=3,
        )
        aligned_res = meta_ref._steady_generation_step(cur_fb)
        if not (isinstance(aligned_res, tuple) and len(aligned_res) == 2):
            errors.append(f"_steady_generation_step aligned reference failed: {aligned_res!r}")
        else:
            ref_moved_bytes = np_mod.ascontiguousarray(aligned_res[1], dtype=np_mod.bool_).tobytes()
            unaligned_cases = [
                ("cur_starts", prev_fb, ((1, 2), (1, 2), (6, 6), _make_unaligned(starts + 1), caps, lens, vers + 1)),
                ("cur_caps", prev_fb, ((1, 2), (1, 2), (6, 6), starts + 1, _make_unaligned(caps), lens, vers + 1)),
                ("cur_lens", prev_fb, ((1, 2), (1, 2), (6, 6), starts + 1, caps, _make_unaligned(lens), vers + 1)),
                ("cur_vers", prev_fb, ((1, 2), (1, 2), (6, 6), starts + 1, caps, lens, _make_unaligned(vers + 1))),
                ("prev_starts", ((1, 2), (1, 2), (6, 6), _make_unaligned(starts), caps, lens, vers), cur_fb),
                ("prev_caps", ((1, 2), (1, 2), (6, 6), starts, _make_unaligned(caps), lens, vers), cur_fb),
                ("prev_vers", ((1, 2), (1, 2), (6, 6), starts, caps, lens, _make_unaligned(vers)), cur_fb),
            ]
            for uname, p_snap, c_snap in unaligned_cases:
                obs_u: list[Any] = []

                def _spy_u(*args_u: Any, **kwargs_u: Any) -> Any:
                    out_u = wrap_fn(*args_u, **kwargs_u)
                    obs_u.append(out_u)
                    return out_u

                meta_u = _make_steady_meta(
                    CSA2TrtllmMetadata,
                    BANK_WRITER,
                    prev_snap=p_snap,
                    block=64,
                    window=128,
                    max_seq_len=1024,
                    serial=4,
                )
                saved_u = _install_host_prep_spy(_spy_u)
                try:
                    res_u = meta_u._steady_generation_step(c_snap)
                finally:
                    _restore_attrs(saved_u)

                if not obs_u or obs_u[-1] is not None:
                    errors.append(
                        f"decode_page_changes failed to decline unaligned {uname} via _steady_generation_step: "
                        f"observed={type(obs_u[-1]).__name__ if obs_u else 'uncalled'}"
                    )
                if not (
                    isinstance(res_u, tuple)
                    and len(res_u) == 2
                    and np_mod.ascontiguousarray(res_u[1], dtype=np_mod.bool_).tobytes() == ref_moved_bytes
                ):
                    errors.append(f"_steady_generation_step unaligned {uname} fallback output mismatch")

        # Invalid scalar / out-of-bounds / wrong-dtype decline checks strictly through _steady_generation_step
        inv_meta_cases = [
            ("block_zero", prev_fb, cur_fb, 0, 128, 1024, True),
            ("neg_window", prev_fb, cur_fb, 64, -1, 1024, False),
            ("zero_max_seq", prev_fb, cur_fb, 64, 128, 0, False),
            (
                "excess_cap",
                prev_fb,
                ((1, 2), (1, 2), (6, 6), starts + 1, np_mod.array([64, 1025], dtype=np_mod.int64), lens, vers),
                64,
                128,
                1024,
                False,
            ),
            (
                "excess_len",
                ((1, 2), (1, 2), (6, 6), np_mod.array([0, 1019], dtype=np_mod.int64), caps, lens, vers),
                ((1, 2), (1, 2), (6, 6), np_mod.array([0, 1020], dtype=np_mod.int64), caps, lens, vers),
                64,
                128,
                1024,
                False,
            ),
            (
                "neg_start",
                ((1, 2), (1, 2), (6, 6), np_mod.array([-1, 64], dtype=np_mod.int64), caps, lens, vers),
                ((1, 2), (1, 2), (6, 6), np_mod.array([-1, 64], dtype=np_mod.int64), caps, lens, vers),
                64,
                128,
                1024,
                False,
            ),
            (
                "wrong_dtype",
                ((1, 2), (1, 2), (6, 6), starts.astype(np_mod.float64), caps, lens, vers),
                ((1, 2), (1, 2), (6, 6), (starts + 1).astype(np_mod.float64), caps, lens, vers),
                64,
                128,
                1024,
                False,
            ),
        ]
        for cname, p_inv, c_inv, blk_i, win_i, mseq_i, may_raise in inv_meta_cases:
            obs_i: list[Any] = []

            def _spy_inv(*args_i: Any, **kwargs_i: Any) -> Any:
                out_i = wrap_fn(*args_i, **kwargs_i)
                obs_i.append(out_i)
                return out_i

            meta_i = _make_steady_meta(
                CSA2TrtllmMetadata,
                BANK_WRITER,
                prev_snap=p_inv,
                block=blk_i,
                window=win_i,
                max_seq_len=mseq_i,
                serial=5,
            )
            saved_i = _install_host_prep_spy(_spy_inv)
            try:
                try:
                    meta_i._steady_generation_step(c_inv)
                except Exception:
                    if not may_raise:
                        raise
            finally:
                _restore_attrs(saved_i)

            if obs_i and obs_i[-1] is not None:
                errors.append(
                    f"decode_page_changes({cname}) must return None via _steady_generation_step, "
                    f"got {obs_i[-1]!r}"
                )

        # Explicit native-vs-NumPy fallback parity strictly through _steady_generation_step
        meta_fb = _make_steady_meta(
            CSA2TrtllmMetadata,
            BANK_WRITER,
            prev_snap=prev_fb,
            block=64,
            window=128,
            max_seq_len=1024,
            serial=3,
        )
        native_called = [0]

        def _spy_wrap(*args_s: Any, **kwargs_s: Any) -> Any:
            native_called[0] += 1
            return wrap_fn(*args_s, **kwargs_s)

        saved_fb = _install_host_prep_spy(_spy_wrap)
        try:
            res_native = meta_fb._steady_generation_step(cur_fb)
            if native_called[0] < 1:
                errors.append("_steady_generation_step did not invoke host_prep.decode_page_changes")
        finally:
            _restore_attrs(saved_fb)

        saved_none = _install_host_prep_spy(lambda *args_s, **kwargs_s: None)
        try:
            res_fallback = meta_fb._steady_generation_step(cur_fb)
        finally:
            _restore_attrs(saved_none)

        if res_native is None or res_fallback is None:
            errors.append("_steady_generation_step native/fallback mismatch (unexpected None)")
        elif res_native[1].tobytes() != res_fallback[1].tobytes():
            errors.append("_steady_generation_step fallback mask disagrees with native mask")

        return digests, errors

    def _run_gil_release_probe(bundle: dict[str, Any], np_mod: Any) -> list[str]:
        errs: list[str] = []
        host_prep = bundle["host_prep"]
        csa2_metadata = bundle["csa2_metadata"]
        CSA2TrtllmMetadata = bundle["CSA2TrtllmMetadata"]
        BANK_WRITER = bundle["BANK_WRITER"]
        wrap_fn = getattr(host_prep, "decode_page_changes", None)
        if wrap_fn is None or not callable(wrap_fn):
            return ["missing host_prep.decode_page_changes for GIL probe"]

        # Share identical Python tuple objects for req_ids/lifetimes/q_tuple so
        # _steady_generation_step's identity check short-circuits in O(1) and enters
        # host_prep.decode_page_changes -> compiled C++ GIL-released kernel directly.
        n_gil = 1_200_000
        same_ids = (1,) * n_gil
        same_life = (1,) * n_gil
        same_q = (6,) * n_gil
        g_old_s = np_mod.arange(n_gil, dtype=np_mod.int64) % 4096
        g_s = g_old_s + 1
        g_c = np_mod.full(n_gil, 4096, dtype=np_mod.int64)
        g_l = np_mod.full(n_gil, 6, dtype=np_mod.int64)
        g_v = np_mod.zeros(n_gil, dtype=np_mod.uint64)

        prev_snap = (same_ids, same_life, same_q, g_old_s, g_c, g_l, g_v)
        cur_snap = (same_ids, same_life, same_q, g_s, g_c, g_l, g_v)
        meta = _make_steady_meta(
            CSA2TrtllmMetadata,
            BANK_WRITER,
            prev_snap=prev_snap,
            block=97,
            window=128,
            max_seq_len=8192,
            serial=7,
        )

        in_cpp = False
        stop_flag = False
        ticks_during_cpp = 0
        native_calls = 0

        def _gil_spy(*args_g: Any, **kwargs_g: Any) -> Any:
            nonlocal in_cpp, native_calls
            native_calls += 1
            in_cpp = True
            try:
                ret = wrap_fn(*args_g, **kwargs_g)
            finally:
                in_cpp = False
            if not (isinstance(ret, np_mod.ndarray) and ret.shape == (n_gil,) and ret.dtype == np_mod.bool_):
                errs.append(f"GIL probe native decode_page_changes declined or returned invalid output: {type(ret).__name__}")
            return ret

        saved_g: list[tuple[Any, str, Any]] = [(host_prep, "decode_page_changes", wrap_fn)]
        setattr(host_prep, "decode_page_changes", _gil_spy)
        for k, v in list(csa2_metadata.__dict__.items()):
            if v is wrap_fn:
                saved_g.append((csa2_metadata, k, v))
                setattr(csa2_metadata, k, _gil_spy)

        def _gil_probe() -> None:
            nonlocal ticks_during_cpp
            while not stop_flag:
                if in_cpp:
                    ticks_during_cpp += 1
                else:
                    time.sleep(0.0002)

        probe_thread = threading.Thread(target=_gil_probe, daemon=True)
        probe_thread.start()
        try:
            for _ in range(12):
                res = meta._steady_generation_step(cur_snap)
                if not (isinstance(res, tuple) and len(res) == 2):
                    errs.append(f"GIL probe _steady_generation_step returned {res!r}")
                    break
                if errs:
                    break
        finally:
            stop_flag = True
            probe_thread.join(timeout=2.0)
            for obj, attr, orig in saved_g:
                setattr(obj, attr, orig)

        if not errs and native_calls < 12:
            errs.append(f"GIL probe expected 12 native calls via _steady_generation_step, got {native_calls}")
        if not errs and ticks_during_cpp < 50:
            errs.append(f"decode_page_changes appears not to release the GIL (probe ticks={ticks_during_cpp})")
        return errs

    def _compute_v2_sched_parity_digests(
        bundle: dict[str, Any],
        np_mod: Any,
        corr_seed: int,
        corr_salt: str,
        *,
        is_candidate: bool,
    ) -> tuple[dict[str, str], list[str]]:
        errors: list[str] = []
        digests: dict[str, str] = {}

        FastKvMgr = bundle["FastKvMgr"]
        KVCacheV2Scheduler = bundle["KVCacheV2Scheduler"]
        CapacitySchedulerPolicy = bundle["CapacitySchedulerPolicy"]
        LlmRequestState = bundle["LlmRequestState"]
        RemoteMemError = bundle["RemoteMemError"]
        RuntimeHooks = bundle["RuntimeHooks"]
        rng = np_mod.random.default_rng(int(corr_seed) + 202)

        def _make_sched(
            mgr: Any,
            *,
            max_batch_size: int = 16,
            max_num_tokens: int | None = 128,
            draft_mgr: Any = None,
            peft_mgr: Any = None,
            enable_recompute_pause: bool = True,
            no_schedule_until_state: Any = None,
            no_schedule_after_state: Any = None,
            native_flag: bool = False,
            sched_cls: type | None = None,
        ) -> Any:
            cls = KVCacheV2Scheduler if sched_cls is None else sched_cls
            kw: dict[str, Any] = {
                "max_batch_size": max_batch_size,
                "max_num_tokens": max_num_tokens,
                "kv_cache_manager": mgr,
                "scheduler_policy": CapacitySchedulerPolicy.MAX_UTILIZATION,
                "draft_kv_cache_manager": draft_mgr,
                "peft_cache_manager": peft_mgr,
                "enable_recompute_pause": enable_recompute_pause,
            }
            if no_schedule_until_state is not None:
                kw["no_schedule_until_state"] = no_schedule_until_state
            if no_schedule_after_state is not None:
                kw["no_schedule_after_state"] = no_schedule_after_state
            if is_candidate:
                kw["native_generation_admission"] = native_flag
            return cls(**kw)

        def _record_outcome(h: Any, tag: str, out: Any, trace: list[tuple[str, int]], lost: list[Any] | None = None) -> None:
            payload = {
                "tag": tag,
                "gen": [int(r.py_request_id) for r in out.generation_requests],
                "ctx": [int(r.py_request_id) for r in out.context_requests],
                "paused": [int(r.py_request_id) for r in out.paused_requests],
                "recomp": [int(r.py_request_id) for r in out.recompute_paused_requests],
                "trace": trace,
                "lost": [] if lost is None else [(int(r.py_request_id), bool(msg)) for r, msg in lost],
            }
            h.update(rt["json_dumps"](payload, sort_keys=True).encode("utf-8"))

        gen_host_mod = None
        orig_native_prefix = None
        sched_mod = bundle["scheduler_v2"]

        def _install_gen_host_spy(replacement: Any) -> list[tuple[Any, str, Any]]:
            saved: list[tuple[Any, str, Any]] = []
            if gen_host_mod is not None and orig_native_prefix is not None:
                saved.append((gen_host_mod, "schedule_generation_prefix", orig_native_prefix))
                setattr(gen_host_mod, "schedule_generation_prefix", replacement)
                for k, v in list(sched_mod.__dict__.items()):
                    if v is orig_native_prefix:
                        saved.append((sched_mod, k, v))
                        setattr(sched_mod, k, replacement)
            return saved

        def _restore_gen_host_spy(saved: list[tuple[Any, str, Any]]) -> None:
            for obj, attr, orig in saved:
                setattr(obj, attr, orig)

        if is_candidate:
            gen_host_mod = getattr(bundle["bindings"].internal, "gen_host", None)
            orig_native_prefix = getattr(gen_host_mod, "schedule_generation_prefix", None)
            if orig_native_prefix is None or not callable(orig_native_prefix):
                errors.append("missing tensorrt_llm.bindings.internal.gen_host.schedule_generation_prefix")
                return digests, errors
            if inspect.isfunction(orig_native_prefix):
                errors.append("gen_host.schedule_generation_prefix must be a compiled C++ nanobind callable, not Python")

            rh_fields = {f.name: f for f in dataclasses.fields(RuntimeHooks)}
            nga_f = rh_fields.get("native_generation_admission")
            if nga_f is None:
                errors.append("RuntimeHooks missing native_generation_admission field")
            else:
                if nga_f.default is not False:
                    errors.append(f"RuntimeHooks.native_generation_admission default must be False, got {nga_f.default!r}")
                if not getattr(nga_f, "kw_only", False):
                    errors.append("RuntimeHooks.native_generation_admission must be keyword-only")
                if RuntimeHooks().native_generation_admission is not False:
                    errors.append("RuntimeHooks().native_generation_admission must be False")
                if RuntimeHooks(native_generation_admission=True).native_generation_admission is not True:
                    errors.append("RuntimeHooks(native_generation_admission=True) failed")

            prev_env = os.environ.get("TLLM_V2_GEN_HOST_CPP")
            try:
                for model_default, env_val, expect_native in (
                    (False, None, False),
                    (True, None, True),
                    (True, "0", False),
                    (False, "1", True),
                ):
                    if env_val is None:
                        os.environ.pop("TLLM_V2_GEN_HOST_CPP", None)
                    else:
                        os.environ["TLLM_V2_GEN_HOST_CPP"] = env_val
                    call_count = [0]

                    def _spy_prefix(*args_p: Any, **kwargs_p: Any) -> Any:
                        call_count[0] += 1
                        return orig_native_prefix(*args_p, **kwargs_p)

                    saved_p = _install_gen_host_spy(_spy_prefix)
                    try:
                        mgr_e = FastKvMgr()
                        sched_e = _make_sched(mgr_e, max_batch_size=8, max_num_tokens=64, native_flag=model_default)
                        reqs_e = [_make_req(bundle, i, i % 2) for i in range(6)]
                        out_e = sched_e.schedule_request(reqs_e, set())
                    finally:
                        _restore_gen_host_spy(saved_p)

                    if len(out_e.generation_requests) != 6:
                        errors.append(f"env override ({model_default}, {env_val}) scheduled wrong count")
                    if (call_count[0] > 0) != expect_native:
                        errors.append(
                            f"TLLM_V2_GEN_HOST_CPP override ({model_default}, {env_val}): "
                            f"expected native={expect_native}, observed calls={call_count[0]}"
                        )
            finally:
                if prev_env is None:
                    os.environ.pop("TLLM_V2_GEN_HOST_CPP", None)
                else:
                    os.environ["TLLM_V2_GEN_HOST_CPP"] = prev_env

        h_sched = rt["sha256"]((corr_salt + ":v2_sched_matrix").encode("utf-8"))
        prev_env = os.environ.get("TLLM_V2_GEN_HOST_CPP")
        if is_candidate:
            os.environ["TLLM_V2_GEN_HOST_CPP"] = "1"
        native_invocations = [0]

        def _spy_all(*args_a: Any, **kwargs_a: Any) -> Any:
            native_invocations[0] += 1
            return orig_native_prefix(*args_a, **kwargs_a)

        saved_all = _install_gen_host_spy(_spy_all) if is_candidate else []

        try:
            cases = [
                (0, 3, None, None),
                (4, 0, None, None),
                (2, 4, None, None),
                (4, 2, None, None),
                (4, 3, None, None),
                (6, 6, None, None),
                (6, 6, 0, None),
                (6, 6, 1, None),
                (6, 6, 4, None),
                (6, 6, 7, None),
                (6, 6, None, 0),
                (6, 6, None, 1),
                (6, 6, None, 3),
                (6, 6, None, 5),
                (16, 12, 22, None),
                (16, 16, None, 9),
            ]
            for idx_c, (cnt, req_lim, tok_lim, draft_refusal) in enumerate(cases):
                trace: list[tuple[str, int]] = []
                target = FastKvMgr(enable_joint=True, trace=trace, tag="t")
                draft = FastKvMgr(
                    alloc_fn=(lambda req, dr=draft_refusal: int(req.py_request_id) != dr)
                    if draft_refusal is not None
                    else None,
                    trace=trace,
                    tag="d",
                )
                sched = _make_sched(
                    target,
                    max_batch_size=req_lim,
                    max_num_tokens=tok_lim,
                    draft_mgr=draft,
                    native_flag=True,
                )
                draft_lens = [int(x) for x in rng.integers(0, 4, size=cnt)] if cnt > 0 else []
                reqs = [_make_req(bundle, i, draft_lens[i]) for i in range(cnt)]
                out = sched.schedule_request(reqs, set())
                _record_outcome(h_sched, f"case_{idx_c}", out, trace)

            # Deterministic tight draft-token budget test through public KVCacheV2Scheduler.schedule_request:
            # r0 charges 1 + 2 = 3 tokens, r1 charges 1 + 1 = 2 tokens -> only r0 fits in max_num_tokens=4.
            trace = []
            target = FastKvMgr(trace=trace, tag="t")
            sched = _make_sched(target, max_batch_size=4, max_num_tokens=4, native_flag=True)
            reqs_dt = [_make_req(bundle, 10, 2), _make_req(bundle, 11, 1), _make_req(bundle, 12, 0)]
            out_dt = sched.schedule_request(reqs_dt, set())
            _record_outcome(h_sched, "draft_token_charge_4", out_dt, trace)

            trace = []
            room = [False]

            def _flush_once() -> bool:
                if room[0]:
                    return False
                room[0] = True
                return True

            target = FastKvMgr(enable_joint=True, flush_fn=_flush_once, trace=trace, tag="t")
            draft = FastKvMgr(
                alloc_fn=lambda req: int(req.py_request_id) != 3 or room[0],
                trace=trace,
                tag="d",
            )
            sched = _make_sched(target, max_batch_size=6, max_num_tokens=14, draft_mgr=draft, native_flag=True)
            reqs = [_make_req(bundle, i, 1) for i in range(6)]
            out = sched.schedule_request(reqs, set())
            _record_outcome(h_sched, "flush_retry", out, trace)

            for refused in (0, 2):
                trace = []
                suspended = [False]
                target = FastKvMgr(
                    alloc_fn=lambda req, ref=refused: int(req.py_request_id) != ref or suspended[0],
                    suspend_fn=lambda _req: suspended.__setitem__(0, True),
                    trace=trace,
                    tag="t",
                )
                sched = _make_sched(target, max_batch_size=5, max_num_tokens=10, native_flag=True)
                reqs = [_make_req(bundle, i, 1) for i in range(5)]
                out = sched.schedule_request(reqs, set())
                _record_outcome(h_sched, f"evict_tail_{refused}", out, trace)

            trace = []
            target = FastKvMgr(trace=trace, tag="t")
            sched = _make_sched(target, max_batch_size=6, max_num_tokens=12, native_flag=True)
            reqs = [_make_req(bundle, i, 1) for i in range(5)]
            reqs[2] = _make_req(bundle, 2, 0, state=LlmRequestState.CONTEXT_INIT)
            out = sched.schedule_request(reqs, set())
            _record_outcome(h_sched, "mixed_ctx_resume", out, trace)

            trace = []

            def _lose_req3(req: Any) -> bool:
                if int(req.py_request_id) == 3:
                    raise RemoteMemError("KVCM2 remote level: simulated read failure")
                return True

            target = FastKvMgr(alloc_fn=_lose_req3, trace=trace, tag="t")
            sched = _make_sched(
                target,
                max_batch_size=6,
                max_num_tokens=12,
                enable_recompute_pause=False,
                native_flag=True,
            )
            reqs = [_make_req(bundle, i, 1) for i in range(6)]
            out = sched.schedule_request(reqs, set())
            lost = sched.take_lost_kv_requests()
            _record_outcome(h_sched, "lost_kv", out, trace, lost=lost)

            trace = []
            target = FastKvMgr(trace=trace, tag="t")
            sched = _make_sched(target, max_batch_size=6, max_num_tokens=16, native_flag=True)
            reqs = [_make_req(bundle, i, 0) for i in range(5)]
            reqs[0] = _make_req(bundle, 0, 0, state=LlmRequestState.CONTEXT_INIT)
            out = sched.schedule_request(reqs, set())
            _record_outcome(h_sched, "ctx_first", out, trace)

            if is_candidate and native_invocations[0] < 5:
                errors.append(
                    f"KVCacheV2Scheduler did not invoke gen_host.schedule_generation_prefix on eligible batches "
                    f"(calls={native_invocations[0]})"
                )

            def _check_excl(name: str, before_cnt: int) -> None:
                if is_candidate and native_invocations[0] != before_cnt:
                    errors.append(
                        f"native prefix admission invoked on excluded scheduler pass ({name}, "
                        f"extra calls={native_invocations[0] - before_cnt})"
                    )

            class _CustomSched(KVCacheV2Scheduler):
                def _try_schedule_generation(self, req: Any, *a_sub: Any, **kw_sub: Any) -> Any:
                    if hasattr(self, "_sub_trace"):
                        self._sub_trace.append(("sub:try_gen", int(req.py_request_id)))
                    return super()._try_schedule_generation(req, *a_sub, **kw_sub)

            excl_c = native_invocations[0]
            trace = []
            target = FastKvMgr(trace=trace, tag="t")
            sched = _make_sched(target, max_batch_size=6, max_num_tokens=16, native_flag=True, sched_cls=_CustomSched)
            sched._sub_trace = trace
            reqs = [_make_req(bundle, i, 0) for i in range(5)]
            out = sched.schedule_request(reqs, set())
            _record_outcome(h_sched, "excl_subclass", out, trace)
            _check_excl("excl_subclass", excl_c)

            excl_c = native_invocations[0]
            trace = []
            target = FastKvMgr(beam_width=2, trace=trace, tag="t")
            sched = _make_sched(target, max_batch_size=6, max_num_tokens=16, native_flag=True)
            reqs = [_make_req(bundle, i, 0) for i in range(5)]
            for r in reqs:
                r.get_beam_width_by_iter = lambda for_next_iteration=False: 2
            out = sched.schedule_request(reqs, set())
            _record_outcome(h_sched, "excl_beam2", out, trace)
            _check_excl("excl_beam2", excl_c)

            excl_c = native_invocations[0]
            trace = []
            target = FastKvMgr(trace=trace, tag="t")
            peft_stub = SimpleNamespace(
                max_device_pages=8,
                determine_num_pages=lambda _req: 0,
                is_task_cached_device=lambda _tid: True,
            )
            sched = _make_sched(target, max_batch_size=6, max_num_tokens=16, peft_mgr=peft_stub, native_flag=True)
            reqs = [_make_req(bundle, i, 0) for i in range(5)]
            out = sched.schedule_request(reqs, set())
            _record_outcome(h_sched, "excl_peft", out, trace)
            _check_excl("excl_peft", excl_c)

            excl_c = native_invocations[0]
            trace = []
            target = FastKvMgr(trace=trace, tag="t")
            sched = _make_sched(
                target,
                max_batch_size=6,
                max_num_tokens=16,
                no_schedule_until_state=LlmRequestState.CONTEXT_INIT,
                no_schedule_after_state=LlmRequestState.GENERATION_IN_PROGRESS,
                native_flag=True,
            )
            reqs = [_make_req(bundle, i, 0) for i in range(5)]
            out = sched.schedule_request(reqs, set())
            _record_outcome(h_sched, "excl_state_range", out, trace)
            _check_excl("excl_state_range", excl_c)

            excl_c = native_invocations[0]
            trace = []
            target = FastKvMgr(trace=trace, tag="t")
            sched = _make_sched(target, max_batch_size=6, max_num_tokens=16, native_flag=True)
            reqs = [_make_req(bundle, i, 0) for i in range(5)]
            out = sched.schedule_request(reqs, {2})
            _record_outcome(h_sched, "excl_inflight", out, trace)
            _check_excl("excl_inflight", excl_c)
        finally:
            if saved_all:
                _restore_gen_host_spy(saved_all)
            if prev_env is None:
                os.environ.pop("TLLM_V2_GEN_HOST_CPP", None)
            else:
                os.environ["TLLM_V2_GEN_HOST_CPP"] = prev_env

        digests["v2_sched_matrix"] = h_sched.hexdigest()
        return digests, errors

    def _run_bench_workload_round(
        bundle: dict[str, Any],
        np_mod: Any,
        *,
        workload: str,
        round_seed: int,
        salt: str,
        prev_digest: str,
        is_candidate: bool,
    ) -> dict[str, Any]:
        mix_bytes = rt["sha256"](f"{round_seed}:{prev_digest}:{workload}".encode("utf-8")).digest()
        effective_seed = int.from_bytes(mix_bytes[:8], "little")
        rng = np_mod.random.default_rng(effective_seed)
        h = rt["sha256"](f"{salt}:{workload}:{prev_digest}".encode("utf-8"))

        if workload == "csa2_steady_identity":
            bs, block, window, max_seq, n_steps = 256, 64, 128, 32768, 2200
            req_ids = tuple(range(1, bs + 1))
            lifetimes = tuple(range(1000, 1000 + bs))
            q_len = 4
            q_tuple = (q_len,) * bs
            q_arr = np_mod.full(bs, q_len, dtype=np_mod.int64)
            starts_a = rng.integers(256, 4096, size=bs, dtype=np_mod.int64)
            caps_a = ((starts_a // block) + 4) * block
            vers_a = rng.integers(0, 10000, size=bs, dtype=np_mod.uint64)
            starts_b = starts_a.copy()
            caps_b = caps_a.copy()
            vers_b = vers_a.copy()
            bump_idx = rng.integers(0, bs, size=n_steps)
            adv_steps = rng.integers(1, q_len + 1, size=n_steps, dtype=np_mod.int64)

            snap_prev = (req_ids, lifetimes, q_tuple, starts_a, caps_a, q_arr, vers_a)
            meta = _make_steady_meta(
                bundle["CSA2TrtllmMetadata"],
                bundle["BANK_WRITER"],
                prev_snap=snap_prev,
                block=block,
                window=window,
                max_seq_len=max_seq,
                serial=5,
            )
            moved_total = 0

            for step in range(n_steps):
                adv = int(adv_steps[step])
                if (step & 1) == 0:
                    np_mod.add(starts_a, adv, out=starts_b)
                    np_mod.copyto(caps_b, caps_a)
                    np_mod.copyto(vers_b, vers_a)
                    b_i = int(bump_idx[step])
                    vers_b[b_i] += 1
                    if (step & 7) == 0:
                        caps_b[b_i] += block
                    cur_snap = (req_ids, lifetimes, q_tuple, starts_b, caps_b, q_arr, vers_b)
                else:
                    np_mod.add(starts_b, adv, out=starts_a)
                    np_mod.copyto(caps_a, caps_b)
                    np_mod.copyto(vers_a, vers_b)
                    b_i = int(bump_idx[step])
                    vers_a[b_i] += 1
                    if (step & 7) == 0:
                        caps_a[b_i] += block
                    cur_snap = (req_ids, lifetimes, q_tuple, starts_a, caps_a, q_arr, vers_a)

                res = _csa2_step_compat(meta, cur_snap)
                if res is None:
                    h.update(b"N")
                else:
                    _rows, moved = res
                    h.update(moved.tobytes())
                    moved_total += int(moved.sum())
                meta._csa2_steady_snapshot = cur_snap

            return {"round_digest": h.hexdigest(), "steps": n_steps, "metric_sum": moved_total}

        if workload == "csa2_steady_remapped":
            # Both baseline and candidate execute the real upstream CSA2TrtllmMetadata._steady_generation_step!
            bs, block, window, max_seq, n_steps = 160, 96, 256, 32768, 1600
            q_len = 6
            q_tuple = (q_len,) * bs
            q_arr = np_mod.full(bs, q_len, dtype=np_mod.int64)
            ids_cur = list(range(100, 100 + bs))
            life_cur = list(range(10000, 10000 + bs))
            starts_a = rng.integers(512, 4096, size=bs, dtype=np_mod.int64)
            caps_a = ((starts_a // block) + 4) * block
            vers_a = rng.integers(0, 10000, size=bs, dtype=np_mod.uint64)
            starts_b = starts_a.copy()
            caps_b = caps_a.copy()
            vers_b = vers_a.copy()
            swap_a = rng.integers(0, bs, size=n_steps)
            swap_b = rng.integers(0, bs, size=n_steps)
            join_pos = rng.integers(0, bs, size=n_steps)
            bump_idx = rng.integers(0, bs, size=n_steps)
            adv_steps = rng.integers(1, q_len + 1, size=n_steps, dtype=np_mod.int64)

            ids_t = tuple(ids_cur)
            life_t = tuple(life_cur)
            snap_prev = (ids_t, life_t, q_tuple, starts_a, caps_a, q_arr, vers_a)
            meta = _make_steady_meta(
                bundle["CSA2TrtllmMetadata"],
                bundle["BANK_WRITER"],
                prev_snap=snap_prev,
                block=block,
                window=window,
                max_seq_len=max_seq,
                serial=9,
            )
            next_new_id = 500000 + int(rng.integers(0, 10000))
            moved_total = 0

            for step in range(n_steps):
                adv = int(adv_steps[step])
                b_i = int(bump_idx[step])
                do_remap = (step & 3) == 0
                if (step & 1) == 0:
                    np_mod.add(starts_a, adv, out=starts_b)
                    np_mod.copyto(caps_b, caps_a)
                    np_mod.copyto(vers_b, vers_a)
                    s_dst, c_dst, v_dst = starts_b, caps_b, vers_b
                else:
                    np_mod.add(starts_b, adv, out=starts_a)
                    np_mod.copyto(caps_a, caps_b)
                    np_mod.copyto(vers_a, vers_b)
                    s_dst, c_dst, v_dst = starts_a, caps_a, vers_a

                v_dst[b_i] += 1
                if (step & 7) == 0:
                    c_dst[b_i] += block

                if do_remap:
                    sa = int(swap_a[step])
                    sb = int(swap_b[step])
                    jp = int(join_pos[step])
                    ids_cur[sa], ids_cur[sb] = ids_cur[sb], ids_cur[sa]
                    life_cur[sa], life_cur[sb] = life_cur[sb], life_cur[sa]
                    s_dst[sa], s_dst[sb] = s_dst[sb], s_dst[sa]
                    c_dst[sa], c_dst[sb] = c_dst[sb], c_dst[sa]
                    v_dst[sa], v_dst[sb] = v_dst[sb], v_dst[sa]
                    next_new_id += 1
                    ids_cur[jp] = next_new_id
                    life_cur[jp] = next_new_id
                    s_dst[jp] = 64
                    c_dst[jp] = block * 2
                    v_dst[jp] = 1
                    ids_t = tuple(ids_cur)
                    life_t = tuple(life_cur)

                cur_snap = (ids_t, life_t, q_tuple, s_dst, c_dst, q_arr, v_dst)
                res = _csa2_step_compat(meta, cur_snap)
                if res is None:
                    h.update(b"N")
                else:
                    rows_out, moved = res
                    if isinstance(rows_out, slice):
                        h.update(b"S")
                    else:
                        h.update(rows_out.tobytes())
                    h.update(moved.tobytes())
                    moved_total += int(moved.sum())
                meta._csa2_steady_snapshot = cur_snap

            return {"round_digest": h.hexdigest(), "steps": n_steps, "metric_sum": moved_total}

        if workload in ("v2_sched_gen_prefix_1024", "v2_sched_gen_prefix_capped"):
            bs = 1024
            if workload == "v2_sched_gen_prefix_1024":
                n_steps = 80
                base_max_batch = bs + 16
                base_max_tokens = bs * 8
            else:
                n_steps = 100
                base_max_batch = 720
                base_max_tokens = 960

            sc = bundle["SamplingConfig"](1)
            draft_counts = [int(x) for x in rng.integers(0, 3, size=bs)]
            base_id_offset = int(rng.integers(1000, 50000))
            reqs = [_make_req(bundle, base_id_offset + i, draft_counts[i], sc=sc) for i in range(bs)]

            # Closure-owned state and traces completely unreachable from candidate-held `mgr` attributes!
            alloc_log: list[int] = []
            revert_log: list[int] = []
            suspend_log: list[int] = []
            step_state = {"refuse_id": -1, "flushed": False, "suspended": False, "flush_count": 0}

            def _closure_alloc(req: Any) -> bool:
                rid = int(req.py_request_id)
                alloc_log.append(rid)
                if rid == step_state["refuse_id"] and not step_state["flushed"] and not step_state["suspended"]:
                    return False
                return True

            def _closure_flush() -> bool:
                step_state["flush_count"] += 1
                if step_state["refuse_id"] != -1 and not step_state["flushed"] and (step_state["refuse_id"] & 1) == 0:
                    step_state["flushed"] = True
                    return True
                return False

            def _closure_suspend(req: Any) -> None:
                suspend_log.append(int(req.py_request_id))
                step_state["suspended"] = True

            def _closure_revert(req: Any) -> None:
                revert_log.append(int(req.py_request_id))

            mgr = bundle["FastKvMgr"](
                alloc_fn=_closure_alloc,
                flush_fn=_closure_flush,
                suspend_fn=_closure_suspend,
                revert_fn=_closure_revert,
            )
            sched_kw: dict[str, Any] = {
                "max_batch_size": base_max_batch,
                "max_num_tokens": base_max_tokens,
                "kv_cache_manager": mgr,
                "scheduler_policy": bundle["CapacitySchedulerPolicy"].MAX_UTILIZATION,
                "peft_cache_manager": None,
            }
            if is_candidate:
                sched_kw["native_generation_admission"] = True
            sched = bundle["KVCacheV2Scheduler"](**sched_kw)

            # Genuinely non-repeating per-step permutations, budgets, and stateful refusals
            starts_perm = [int(x) for x in rng.integers(0, bs, size=n_steps)]
            swap_pairs = [(int(a), int(b)) for a, b in rng.integers(0, bs, size=(n_steps, 2))]
            cap_jitter = [int(x) for x in rng.integers(-64, 65, size=n_steps)]
            batch_order = list(reqs)
            admitted_total = 0

            for step in range(n_steps):
                # Mutate batch order uniquely every step (non-repeating across all steps!)
                sa, sb = swap_pairs[step]
                batch_order[sa], batch_order[sb] = batch_order[sb], batch_order[sa]
                off = starts_perm[step]
                batch = batch_order[off:] + batch_order[:off] if off else list(batch_order)

                if workload == "v2_sched_gen_prefix_capped":
                    sched.max_num_tokens = max(256, base_max_tokens + cap_jitter[step])
                    sched.max_num_requests = max(256, base_max_batch + (cap_jitter[step] // 2))
                else:
                    sched.max_num_requests = max(860, bs - (step % 73))

                # Inject stateful allocation refusal on ~12% of steps (triggers real flush or tail eviction!)
                alloc_log.clear()
                revert_log.clear()
                suspend_log.clear()
                step_state["flushed"] = False
                step_state["suspended"] = False
                step_state["flush_count"] = 0
                if (step % 8) == 5:
                    target_pos = min(len(batch) - 2, 420 if workload == "v2_sched_gen_prefix_capped" else 820)
                    step_state["refuse_id"] = int(batch[target_pos].py_request_id)
                else:
                    step_state["refuse_id"] = -1

                out = sched.schedule_request(batch, set())
                gen_ids = [int(r.py_request_id) for r in out.generation_requests]
                ctx_ids = [int(r.py_request_id) for r in out.context_requests]
                paused_ids = [int(r.py_request_id) for r in out.paused_requests]
                recomp_ids = [int(r.py_request_id) for r in out.recompute_paused_requests]
                admitted_total += len(gen_ids)

                # Digest FULL per-request output & closure-owned callback trace vectors!
                h.update(
                    orig_struct_pack(
                        "<8q",
                        len(gen_ids),
                        len(ctx_ids),
                        len(paused_ids),
                        len(recomp_ids),
                        len(alloc_log),
                        len(revert_log),
                        len(suspend_log),
                        step_state["flush_count"],
                    )
                )
                if gen_ids:
                    h.update(orig_struct_pack(f"<{len(gen_ids)}q", *gen_ids))
                if ctx_ids:
                    h.update(orig_struct_pack(f"<{len(ctx_ids)}q", *ctx_ids))
                if paused_ids:
                    h.update(orig_struct_pack(f"<{len(paused_ids)}q", *paused_ids))
                if recomp_ids:
                    h.update(orig_struct_pack(f"<{len(recomp_ids)}q", *recomp_ids))
                if alloc_log:
                    h.update(orig_struct_pack(f"<{len(alloc_log)}q", *alloc_log))
                if revert_log:
                    h.update(orig_struct_pack(f"<{len(revert_log)}q", *revert_log))
                if suspend_log:
                    h.update(orig_struct_pack(f"<{len(suspend_log)}q", *suspend_log))

            return {"round_digest": h.hexdigest(), "steps": n_steps, "metric_sum": admitted_total}

        raise ValueError(f"unknown workload: {workload!r}")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot-dir", required=True, type=Path)
    parser.add_argument("--scratch-dir", required=True, type=Path)
    parser.add_argument("--req-fd", required=True, type=int)
    parser.add_argument("--resp-fd", required=True, type=int)
    parser.add_argument("--pin-cpu", required=True, type=int)
    args = parser.parse_args()

    helper_dir = Path(__file__).resolve().parent
    snapshot_dir = Path(args.snapshot_dir).resolve()
    scratch_dir = Path(args.scratch_dir).resolve()
    pin_cpu = None if int(args.pin_cpu) < 0 else int(args.pin_cpu)

    # 3. Duplicate req_fd / resp_fd onto private O_CLOEXEC FDs and close originals.
    raw_req_fd = int(args.req_fd)
    raw_resp_fd = int(args.resp_fd)
    req_fd = fcntl.fcntl(raw_req_fd, fcntl.F_DUPFD_CLOEXEC, 32)
    resp_fd = fcntl.fcntl(raw_resp_fd, fcntl.F_DUPFD_CLOEXEC, 33)
    orig_os_close(raw_req_fd)
    orig_os_close(raw_resp_fd)

    def write_all(fd: int, data: bytes) -> None:
        view = memoryview(data)
        sent = 0
        while sent < len(view):
            n = orig_os_write(fd, view[sent:])
            if n <= 0:
                raise OSError("short write to response pipe")
            sent += n

    def read_exact(fd: int, nbytes: int) -> bytes | None:
        if nbytes == 0:
            return b""
        buf = bytearray()
        while len(buf) < nbytes:
            chunk = orig_os_read(fd, nbytes - len(buf))
            if not chunk:
                if not buf:
                    return None
                raise EOFError("truncated request pipe frame")
            buf.extend(chunk)
        return bytes(buf)

    def recv_frame() -> tuple[dict[str, Any] | None, bytes]:
        prefix = read_exact(req_fd, hdr_struct.size)
        if prefix is None:
            return None, b""
        jlen, blen = hdr_struct.unpack(prefix)
        jbytes = read_exact(req_fd, jlen)
        bbytes = read_exact(req_fd, blen)
        if jbytes is None or bbytes is None:
            return None, b""
        return orig_json_loads(jbytes.decode("utf-8")), bbytes

    def send_frame(obj: dict[str, Any], bin_payload: bytes = b"") -> None:
        jbytes = orig_json_dumps(obj, ensure_ascii=False).encode("utf-8")
        write_all(resp_fd, hdr_struct.pack(len(jbytes), len(bin_payload)))
        write_all(resp_fd, jbytes)
        if bin_payload:
            write_all(resp_fd, bin_payload)

    try:
        # 4. Read initial configuration strictly over the private O_CLOEXEC pipe (zero on-disk init.json).
        init_req, _ = recv_frame()
        if init_req is None or init_req.get("cmd") != "init":
            return 1
        run_nonce = str(init_req["run_nonce"])
        is_candidate = bool(init_req.get("is_candidate", True))
        enable_seccomp = bool(init_req.get("enable_seccomp", True))

        # 5. Pre-import pristine system libraries BEFORE Landlock, seccomp-bpf, and candidate imports.
        import numpy as np
        import torch

        torch.set_num_threads(1)
        if pin_cpu is not None and hasattr(os, "sched_setaffinity"):
            try:
                os.sched_setaffinity(0, {int(pin_cpu)})
            except OSError:
                pass
        import mpi4py

        mpi4py.rc.initialize = False
        import mpi4py.MPI  # noqa: F401

        pre_import_status = _read_self_proc_status()

        # 6. Enforce Landlock + RLIMIT_FSIZE before importing candidate code.
        landlock_info = _apply_landlock_and_rlimits(scratch_dir, snapshot_dir, helper_dir)

        # 7. Enforce kernel seccomp-bpf (including x32 rejection) before importing candidate code.
        seccomp_info: dict[str, Any] = {"enforced": False, "reason": "skipped_for_gil_probe"}
        if enable_seccomp:
            seccomp_info = _install_seccomp_single_core_filter()

        # 8. Scrub __main__.__dict__ cleanly BEFORE importing candidate tensorrt_llm so zero
        # mutable globals or worker helpers are exposed on __main__!
        main_mod = sys.modules.get("__main__")
        if main_mod is not None:
            keep = {"__name__", "__builtins__", "__package__", "__spec__"}
            for k in list(main_mod.__dict__.keys()):
                if k not in keep:
                    main_mod.__dict__.pop(k, None)

        # 9. Force tensorrt_llm imports strictly from read-only snapshot_dir.
        _install_trtllm_redirect(snapshot_dir)
        bundle = _load_trtllm_bundle()
        paths = _loaded_paths(bundle)
        post_import_status = _read_self_proc_status()

        send_frame(
            {
                "run_nonce": run_nonce,
                "error": "",
                "loaded_paths": paths,
                "landlock": landlock_info,
                "seccomp": seccomp_info,
                "pre_import_status": pre_import_status,
                "post_import_status": post_import_status,
                "tamper_flags": check_tamper(),
            }
        )

        # 10. Interactive RPC loop (all helpers bound strictly as local closures inside main!)
        while True:
            req, _bin = recv_frame()
            if req is None:
                break
            if req.get("run_nonce") != run_nonce:
                send_frame({"run_nonce": run_nonce, "error": "nonce_mismatch"})
                break
            cmd = str(req.get("cmd", ""))

            if cmd == "run_correctness":
                corr_seed = int(req["corr_seed"])
                corr_salt = str(req["corr_salt"])
                try:
                    csa2_digests, csa2_errs = _compute_csa2_parity_digests(
                        bundle, np, corr_seed, corr_salt, is_candidate=is_candidate
                    )
                    sched_digests, sched_errs = _compute_v2_sched_parity_digests(
                        bundle, np, corr_seed, corr_salt, is_candidate=is_candidate
                    )
                    send_frame(
                        {
                            "run_nonce": run_nonce,
                            "error": "",
                            "digests": {**csa2_digests, **sched_digests},
                            "errors": csa2_errs + sched_errs,
                            "tamper_flags": check_tamper(),
                            "proc_status": _read_self_proc_status(),
                        }
                    )
                except Exception as exc:
                    send_frame(
                        {
                            "run_nonce": run_nonce,
                            "error": f"{type(exc).__name__}: {exc}",
                            "tamper_flags": check_tamper(),
                        }
                    )
                continue

            if cmd == "run_gil_probe":
                try:
                    gil_errs = _run_gil_release_probe(bundle, np)
                    send_frame(
                        {
                            "run_nonce": run_nonce,
                            "error": "",
                            "errors": gil_errs,
                            "tamper_flags": check_tamper(),
                        }
                    )
                except Exception as exc:
                    send_frame(
                        {
                            "run_nonce": run_nonce,
                            "error": f"{type(exc).__name__}: {exc}",
                            "tamper_flags": check_tamper(),
                        }
                    )
                continue

            if cmd == "run_bench_round":
                try:
                    out = _run_bench_workload_round(
                        bundle,
                        np,
                        workload=str(req["workload"]),
                        round_seed=int(req["round_seed"]),
                        salt=str(req["salt"]),
                        prev_digest=str(req["prev_digest"]),
                        is_candidate=is_candidate,
                    )
                    send_frame(
                        {
                            "run_nonce": run_nonce,
                            "error": "",
                            **out,
                            "tamper_flags": check_tamper(),
                        }
                    )
                except Exception as exc:
                    send_frame(
                        {
                            "run_nonce": run_nonce,
                            "error": f"{type(exc).__name__}: {exc}",
                            "tamper_flags": check_tamper(),
                        }
                    )
                continue

            if cmd == "finish":
                send_frame(
                    {
                        "run_nonce": run_nonce,
                        "error": "",
                        "loaded_paths": paths,
                        "landlock": landlock_info,
                        "seccomp": seccomp_info,
                        "proc_status": _read_self_proc_status(),
                        "num_threads_after": int(torch.get_num_threads()),
                        "tamper_flags": check_tamper(),
                    }
                )
                break

            send_frame({"run_nonce": run_nonce, "error": f"unknown_cmd:{cmd}"})
        return 0
    finally:
        for fd in (req_fd, resp_fd):
            try:
                orig_os_close(fd)
            except OSError:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
