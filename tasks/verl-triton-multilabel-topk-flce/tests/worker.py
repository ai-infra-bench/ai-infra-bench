#!/usr/bin/env python3
"""Observation-only unprivileged GPU worker for verl-triton-multilabel-topk-flce.

Runs as uid=65534 under `setpriv --no-new-privs`, `env -i`, and `python3 -I`
against a root-owned read-only snapshot of candidate `/workspace/verl`.

Security boundary:
- All authoritative timing (`time.perf_counter()`), full-tensor verification
  over 100% of forward/backward elements, parent-side NVML v2 per-phase VRAM
  gating, idle-GPU hardware roofline/drift probes, and pass/fail verdicts live
  exclusively in the separate trusted root parent process.
- During each parent-timed `run_timed_round` RPC, fresh OS-entropy input seeds
  are delivered with zero pre-materialized future tensors, the candidate executes
  forward+backward, and 100% of the full contiguous `(log_probs, entropy,
  d_hidden, d_weight)` buffers are written into a parent-owned `MFD_ALLOW_SEALING`
  pinned `memfd` shared mapping before `cudaDeviceSynchronize()` and RPC ACK.
- Immediately upon ACK, the trusted root parent stops the clock, terminates and
  convergently reaps ALL uid=65534 processes, verifies zero uid=65534 GPU PIDs
  remain in NVML, and permanently seals the `memfd` read-only/immutable
  (`F_SEAL_WRITE | F_SEAL_GROW | F_SEAL_SHRINK | F_SEAL_SEAL`) before reading
  and verifying 100% of every element of all four tensors.
- Pre-bound local primitives, duplicated non-inheritable FDs, stdout->stderr
  redirection, and `__main__` scrubbing are maintained as defense-in-depth.
"""

from __future__ import annotations


def main() -> int:
    import base64 as _base64_mod
    import ctypes as _ctypes_mod
    import gc as _gc_mod
    import json as _json_mod
    import mmap as _mmap_mod
    import os as _os_mod
    import socket as _socket_mod
    import struct as _struct_mod
    import sys as _sys_mod
    import traceback as _tb_mod
    from typing import Any

    import torch as _torch_mod
    import torch.distributed as _dist_mod

    if len(_sys_mod.argv) != 5:
        raise RuntimeError("usage: worker.py <cmd_fd> <obs_fd> <mem_fd> <mem_bytes>")

    _os_read = _os_mod.read
    _os_write = _os_mod.write
    _os_close = _os_mod.close
    _os_dup = _os_mod.dup
    _os_dup2 = _os_mod.dup2
    _os_set_inheritable = _os_mod.set_inheritable
    _json_dumps = _json_mod.dumps
    _json_loads = _json_mod.loads
    _b64encode = _base64_mod.b64encode
    _gc_collect = _gc_mod.collect
    _format_exc = _tb_mod.format_exc
    _mmap_cls = _mmap_mod.mmap
    _prot_rw = _mmap_mod.PROT_READ | _mmap_mod.PROT_WRITE

    _c_cuda_sync = _torch_mod._C._cuda_synchronize
    _empty_cache = _torch_mod.cuda.empty_cache
    _reset_peak_mem = _torch_mod.cuda.reset_peak_memory_stats
    _max_mem_alloc = _torch_mod.cuda.max_memory_allocated
    _mem_alloc = _torch_mod.cuda.memory_allocated
    _tensor_type = _torch_mod.Tensor
    _device_cls = _torch_mod.device
    _dtype_bf16 = _torch_mod.bfloat16
    _dtype_f32 = _torch_mod.float32
    _dtype_i64 = _torch_mod.int64
    _dtype_u8 = _torch_mod.uint8

    _isfinite = _torch_mod.isfinite
    _generator_cls = _torch_mod.Generator
    _randint = _torch_mod.randint
    _randn = _torch_mod.randn
    _empty = _torch_mod.empty
    _frombuffer = _torch_mod.frombuffer
    _autograd_grad = _torch_mod.autograd.grad
    _no_grad = _torch_mod.no_grad
    _nn_linear = _torch_mod.nn.Linear
    _nn_module = _torch_mod.nn.Module

    _t_detach = _torch_mod.Tensor.detach
    _t_clone = _torch_mod.Tensor.clone
    _t_reshape = _torch_mod.Tensor.reshape
    _t_view = _torch_mod.Tensor.view
    _t_to = _torch_mod.Tensor.to
    _t_contiguous = _torch_mod.Tensor.contiguous
    _t_numpy = _torch_mod.Tensor.numpy
    _t_all = _torch_mod.Tensor.all
    _t_item = _torch_mod.Tensor.item
    _t_sum = _torch_mod.Tensor.sum
    _t_numel = _torch_mod.Tensor.numel
    _t_element_size = _torch_mod.Tensor.element_size
    _t_data_ptr = _torch_mod.Tensor.data_ptr
    _t_requires_grad_ = _torch_mod.Tensor.requires_grad_
    _t_mul_ = _torch_mod.Tensor.mul_
    _t_copy_ = _torch_mod.Tensor.copy_

    _hdr_struct = _struct_mod.Struct(">Q")
    _max_cmd_bytes = 32 * 1024 * 1024

    # Duplicate inherited protocol + commit memfd FDs to private non-inheritable FDs,
    # close originals, redirect stdout -> stderr, and scrub argv + __main__ before import.
    _raw_cmd_fd = int(_sys_mod.argv[1])
    _raw_obs_fd = int(_sys_mod.argv[2])
    _raw_mem_fd = int(_sys_mod.argv[3])
    mem_bytes = int(_sys_mod.argv[4])

    cmd_fd = _os_dup(_raw_cmd_fd)
    _os_set_inheritable(cmd_fd, False)
    _os_close(_raw_cmd_fd)

    obs_fd = _os_dup(_raw_obs_fd)
    _os_set_inheritable(obs_fd, False)
    _os_close(_raw_obs_fd)

    mem_fd = _os_dup(_raw_mem_fd)
    _os_set_inheritable(mem_fd, False)
    _os_close(_raw_mem_fd)

    try:
        _os_dup2(2, 1)
    except OSError:
        pass

    _sys_mod.argv = ["worker.py"]
    _main_mod = _sys_mod.modules.get("__main__")
    if _main_mod is not None:
        for _k in list(_main_mod.__dict__.keys()):
            if _k not in ("__name__", "__builtins__"):
                _main_mod.__dict__.pop(_k, None)

    device = _device_cls("cuda:0")

    # Map parent-owned commit memfd and pin with cudaHostRegister for fast D2H (~50+ GB/s).
    commit_mm = _mmap_cls(mem_fd, mem_bytes, prot=_prot_rw)
    commit_u8 = _frombuffer(commit_mm, dtype=_dtype_u8)
    commit_base_ptr = int(_t_data_ptr(commit_u8))
    _cudart = None
    _pinned_ok = False
    for _libname in ("libcudart.so.13", "libcudart.so.12", "libcudart.so"):
        try:
            _lib = _ctypes_mod.CDLL(_libname)
            _lib.cudaHostRegister.argtypes = [_ctypes_mod.c_void_p, _ctypes_mod.c_size_t, _ctypes_mod.c_uint]
            _lib.cudaHostRegister.restype = _ctypes_mod.c_int
            _lib.cudaHostUnregister.argtypes = [_ctypes_mod.c_void_p]
            _lib.cudaHostUnregister.restype = _ctypes_mod.c_int
            _lib.cudaMemcpy.argtypes = [
                _ctypes_mod.c_void_p,
                _ctypes_mod.c_void_p,
                _ctypes_mod.c_size_t,
                _ctypes_mod.c_int,
            ]
            _lib.cudaMemcpy.restype = _ctypes_mod.c_int
            _cudart = _lib
            break
        except OSError:
            continue

    if _cudart is not None:
        try:
            rc = int(_cudart.cudaHostRegister(commit_base_ptr, mem_bytes, 0))
            if rc == 0:
                _pinned_ok = True
        except Exception:
            _pinned_ok = False

    def _read_exact(fd: int, n: int) -> bytes:
        chunks: list[bytes] = []
        remaining = n
        while remaining > 0:
            data = _os_read(fd, remaining)
            if not data:
                raise EOFError("unexpected EOF on command pipe")
            chunks.append(data)
            remaining -= len(data)
        return b"".join(chunks)

    def _recv_frame(fd: int) -> dict[str, Any]:
        hdr = _read_exact(fd, _hdr_struct.size)
        (length,) = _hdr_struct.unpack(hdr)
        if length <= 0 or length > _max_cmd_bytes:
            raise RuntimeError(f"invalid command frame length: {length}")
        raw = _read_exact(fd, length)
        obj = _json_loads(raw.decode("utf-8"))
        if not isinstance(obj, dict):
            raise RuntimeError("command frame must be a JSON object")
        return obj

    def _send_frame(fd: int, payload: dict[str, Any]) -> None:
        encoded = _json_dumps(payload, ensure_ascii=False).encode("utf-8")
        frame = _hdr_struct.pack(len(encoded)) + encoded
        view = memoryview(frame)
        written = 0
        while written < len(frame):
            n = _os_write(fd, view[written:])
            if n <= 0:
                raise OSError("short write on observation pipe")
            written += n

    def _make_seeded_flce_inputs(
        seed: int,
        shape: tuple[int, ...],
        vocab_size: int,
        topk: int,
        *,
        force_duplicates: bool = True,
        weight_tensor: Any = None,
    ) -> tuple[Any, Any, Any, Any, Any]:
        """Deterministic seeded generator mirroring parent grade.py byte-for-byte."""
        g = _generator_cls(device=device).manual_seed(int(seed))
        hidden = _t_mul_(_randn(shape, dtype=_dtype_bf16, device=device, generator=g), 0.1)
        if weight_tensor is None:
            weight = _t_mul_(_randn((vocab_size, shape[-1]), dtype=_dtype_bf16, device=device, generator=g), 0.1)
        else:
            weight = weight_tensor
        lead_shape = shape[:-1]
        ids_shape = (*lead_shape, topk)
        ids = _randint(0, vocab_size, ids_shape, dtype=_dtype_i64, device=device, generator=g)
        if force_duplicates:
            ids[..., 0] = vocab_size - 1
            if topk >= 2:
                ids[..., 1] = ids[..., 0]
            if topk >= 3:
                ids[..., 2] = 0
            if topk >= 4:
                ids[..., 3] = ids[..., 0]
            if topk >= 5:
                ids[..., 4] = 0
            if topk >= 8:
                ids[..., topk // 2] = ids[..., topk // 2 - 1]
                ids[..., topk - 1] = ids[..., 2]
        g_lp = _randn(ids_shape, dtype=_dtype_f32, device=device, generator=g)
        g_ent = _randn(lead_shape, dtype=_dtype_f32, device=device, generator=g)
        return hidden, weight, ids, g_lp, g_ent

    def _encode_full_tensor(t: Any) -> dict[str, Any]:
        if type(t) is not _tensor_type:
            return {
                "exact_tensor_type": False,
                "actual_type": f"{type(t).__module__}.{type(t).__qualname__}",
            }
        _c_cuda_sync()
        detached = _t_detach(t)
        is_finite = bool(_t_item(_t_all(_isfinite(detached))))
        cpu_contig = _t_contiguous(_t_to(detached, device="cpu"))
        raw_u8 = _t_numpy(_t_view(_t_reshape(cpu_contig, (-1,)), _dtype_u8)).tobytes()
        return {
            "exact_tensor_type": True,
            "is_cuda": bool(t.is_cuda),
            "shape": list(t.shape),
            "dtype": str(t.dtype),
            "is_finite": is_finite,
            "raw_b64": _b64encode(raw_u8).decode("ascii"),
        }

    def _commit_quad_to_memfd(
        lp: Any, ent: Any, dh: Any, dw: Any
    ) -> dict[str, dict[str, Any]]:
        """Write 100% of raw bytes of (lp, ent, dh, dw) into parent-owned pinned memfd."""
        offset = 0
        meta: dict[str, dict[str, Any]] = {}
        for name, t in (("log_probs", lp), ("entropy", ent), ("d_hidden", dh), ("d_weight", dw)):
            if type(t) is not _tensor_type:
                meta[name] = {
                    "exact_tensor_type": False,
                    "actual_type": f"{type(t).__module__}.{type(t).__qualname__}",
                }
                continue
            if not bool(t.is_cuda):
                meta[name] = {
                    "exact_tensor_type": True,
                    "is_cuda": False,
                }
                continue
            t_c = _t_contiguous(_t_detach(t))
            nbytes = int(_t_numel(t_c)) * int(_t_element_size(t_c))
            offset = (offset + 63) & ~63
            if offset + nbytes > mem_bytes:
                raise RuntimeError(f"commit memfd overflow for {name}: need {offset + nbytes} > {mem_bytes}")
            if _cudart is not None:
                rc = int(_cudart.cudaMemcpy(commit_base_ptr + offset, int(_t_data_ptr(t_c)), nbytes, 2))
                if rc != 0:
                    raise RuntimeError(f"cudaMemcpy D2H failed for {name}: rc={rc}")
            else:
                dst_slice = commit_u8[offset : offset + nbytes]
                _t_copy_(dst_slice, _t_view(_t_reshape(t_c, (-1,)), _dtype_u8))
            meta[name] = {
                "exact_tensor_type": True,
                "is_cuda": True,
                "shape": list(t_c.shape),
                "dtype": str(t_c.dtype),
                "offset": offset,
                "nbytes": nbytes,
            }
            offset += nbytes
        _c_cuda_sync()
        return meta

    def _run_loss_and_grad(
        linear_cross_entropy_fn: Any,
        hidden: Any,
        weight: Any,
        ids: Any,
        g_lp: Any,
        g_ent: Any,
        temperature: float,
        grad_mode: str,
        reduction: str = "none",
        dist_process_group: Any = None,
    ) -> tuple[Any, Any, Any, Any]:
        lp, ent = linear_cross_entropy_fn(
            hidden, weight, ids, float(temperature), reduction, dist_process_group, impl_backend="triton"
        )
        if grad_mode == "selected":
            loss = _t_sum(lp * g_lp)
        elif grad_mode == "entropy":
            loss = _t_sum(ent * g_ent)
        elif grad_mode == "both":
            loss = _t_sum(lp * g_lp) + _t_sum(ent * g_ent)
        elif grad_mode == "single_sum":
            loss = _t_sum(lp)
        else:
            raise ValueError(f"unknown grad_mode: {grad_mode}")
        dh, dw = _autograd_grad(loss, (hidden, weight))
        return lp, ent, dh, dw

    def _run_adapter_check(dense_common_mod: Any, seed: int) -> dict[str, Any]:
        """Exercise verl.models.transformers.dense_common.forward_with_triton_backend with topk_labels."""
        try:
            g = _generator_cls(device=device).manual_seed(int(seed))
            bsz, seq, hidden_dim, vocab_size, topk = 2, 7, 128, 2560, 5
            hidden_raw = _t_to(0.1 * _randn((bsz, seq, hidden_dim), dtype=_dtype_f32, device=device, generator=g), _dtype_bf16)
            weight_raw = _t_to(0.1 * _randn((vocab_size, hidden_dim), dtype=_dtype_f32, device=device, generator=g), _dtype_bf16)
            shift_labels = _randint(0, vocab_size, (bsz, seq), dtype=_dtype_i64, device=device, generator=g)
            topk_labels = _randint(0, vocab_size, (bsz, seq, topk), dtype=_dtype_i64, device=device, generator=g)
            topk_labels[..., 0] = shift_labels
            topk_labels[..., 1] = vocab_size - 1
            topk_labels[..., 2] = 0
            g_policy = _randn((bsz, seq), dtype=_dtype_f32, device=device, generator=g)
            g_topk = _randn((bsz, seq, topk), dtype=_dtype_f32, device=device, generator=g)
            g_ent = _randn((bsz, seq), dtype=_dtype_f32, device=device, generator=g)

            hidden_param = _t_requires_grad_(_t_clone(hidden_raw), True)
            lm_head = _nn_linear(hidden_dim, vocab_size, bias=False, device=device, dtype=_dtype_bf16)
            with _no_grad():
                _t_copy_(lm_head.weight, weight_raw)

            class _FakeConfig:
                output_attentions = False
                output_hidden_states = False

            class _FakeOut:
                def __init__(self, h: Any) -> None:
                    self._h = h
                    self.hidden_states = None
                    self.past_key_values = None
                    self.attentions = None

                def __getitem__(self, idx: int) -> Any:
                    if idx == 0:
                        return self._h
                    raise IndexError(idx)

            class _FakeBody(_nn_module):
                def forward(self, input_ids=None, **_kw):
                    return _FakeOut(hidden_param)

            class _FakeLM(_nn_module):
                def __init__(self) -> None:
                    super().__init__()
                    self.config = _FakeConfig()
                    self.model = _FakeBody()
                    self.lm_head = lm_head
                    self._verl_fused_kernels_backend = "triton"

            model = _FakeLM()
            input_ids = _randint(0, vocab_size, (bsz, seq), dtype=_dtype_i64, device=device, generator=g)
            out = dense_common_mod.forward_with_triton_backend(
                model,
                input_ids=input_ids,
                labels=None,
                temperature=0.8,
                shift_labels=shift_labels,
                topk_labels=topk_labels,
                return_dict=True,
            )
            loss = (
                _t_sum(out.log_probs * g_policy)
                + _t_sum(out.topk_log_probs * g_topk)
                + _t_sum(out.entropy * g_ent)
            )
            dh, dw = _autograd_grad(loss, (hidden_param, model.lm_head.weight))
            return {
                "ok": True,
                "log_probs": _encode_full_tensor(out.log_probs),
                "topk_log_probs": _encode_full_tensor(out.topk_log_probs),
                "entropy": _encode_full_tensor(out.entropy),
                "d_hidden": _encode_full_tensor(dh),
                "d_weight": _encode_full_tensor(dw),
            }
        except Exception as exc:
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "tb": _format_exc()[-1000:]}

    def _run_direct_kernel_check(kernels_mod: Any, seed: int) -> dict[str, Any]:
        """Directly exercise efficient_entropy_forward and efficient_entropy_backward on 2D [N, K] labels."""
        try:
            shape = (17, 128)
            vocab_size = 4096
            topk = 7
            temperature = 0.9
            h, w, ids, g_lp, g_ent = _make_seeded_flce_inputs(
                seed, shape, vocab_size, topk, force_duplicates=True
            )
            lp, ent, maximum, acc, ent_b = kernels_mod.efficient_entropy_forward(
                h, w, ids, 0, temperature, None
            )
            dh, dw = kernels_mod.efficient_entropy_backward(
                g_lp, g_ent, h, w, ids, maximum, acc, ent_b, 0, False, temperature, None
            )
            return {
                "ok": True,
                "log_probs": _encode_full_tensor(lp),
                "entropy": _encode_full_tensor(ent),
                "d_hidden": _encode_full_tensor(dh),
                "d_weight": _encode_full_tensor(dw),
            }
        except Exception as exc:
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "tb": _format_exc()[-1000:]}

    def _run_dist_tp1_check(lce_mod: Any, seed: int) -> dict[str, Any]:
        """Exercise the dist_process_group vocabulary-sharded code path with a 1-rank NCCL ProcessGroup."""
        pg_init = False
        try:
            sock = _socket_mod.socket()
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
            sock.close()
            _dist_mod.init_process_group(
                backend="nccl",
                init_method=f"tcp://127.0.0.1:{port}",
                rank=0,
                world_size=1,
            )
            pg_init = True
            pg = _dist_mod.group.WORLD
            h, w, ids, g_lp, g_ent = _make_seeded_flce_inputs(
                seed, (2, 7, 128), 4096, 5, force_duplicates=True
            )
            _t_requires_grad_(h, True)
            _t_requires_grad_(w, True)
            lp, ent, dh, dw = _run_loss_and_grad(
                lce_mod.linear_cross_entropy,
                h,
                w,
                ids,
                g_lp,
                g_ent,
                0.85,
                "both",
                dist_process_group=pg,
            )
            return {
                "ok": True,
                "log_probs": _encode_full_tensor(lp),
                "entropy": _encode_full_tensor(ent),
                "d_hidden": _encode_full_tensor(dh),
                "d_weight": _encode_full_tensor(dw),
            }
        except Exception as exc:
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "tb": _format_exc()[-1000:]}
        finally:
            if pg_init:
                try:
                    _dist_mod.destroy_process_group()
                except Exception:
                    pass

    lce_mod: Any = None
    kernels_mod: Any = None
    dense_common_mod: Any = None

    try:
        while True:
            cmd_obj = _recv_frame(cmd_fd)
            nonce = cmd_obj.get("cmd_nonce")
            cmd = cmd_obj.get("cmd")

            if cmd == "shutdown":
                _send_frame(obs_fd, {"cmd_nonce": nonce, "ok": True, "pinned_memfd": _pinned_ok})
                return 0

            elif cmd == "init_import":
                try:
                    from verl.utils.kernel import kernels as _kernels_mod
                    from verl.utils.kernel import linear_cross_entropy as _lce_mod

                    lce_mod = _lce_mod
                    kernels_mod = _kernels_mod
                    _send_frame(obs_fd, {"cmd_nonce": nonce, "ok": True, "pinned_memfd": _pinned_ok})
                except Exception as exc:
                    _send_frame(obs_fd, {"cmd_nonce": nonce, "ok": False, "error": f"{type(exc).__name__}: {exc}"})

            elif cmd == "init_and_static":
                resp: dict[str, Any] = {
                    "cmd_nonce": nonce,
                    "import_ok": False,
                    "pinned_memfd": _pinned_ok,
                    "errors": [],
                    "validation_checks": {},
                    "direct_cases": {},
                    "single_label_cases": {},
                    "adapter_case": None,
                    "direct_kernel_case": None,
                    "dist_tp1_case": None,
                }
                try:
                    from verl.utils.kernel import kernels as _kernels_mod
                    from verl.utils.kernel import linear_cross_entropy as _lce_mod
                    from verl.models.transformers import dense_common as _dense_common_mod

                    lce_mod = _lce_mod
                    kernels_mod = _kernels_mod
                    dense_common_mod = _dense_common_mod
                    resp["import_ok"] = True
                except Exception as exc:
                    resp["errors"].append(f"import failed: {type(exc).__name__}: {exc}")
                    _send_frame(obs_fd, resp)
                    continue

                def _probe_exc(fn):
                    try:
                        fn()
                        return {"raised": False, "exc_type": None, "msg": ""}
                    except Exception as exc:
                        return {"raised": True, "exc_type": type(exc).__name__, "msg": str(exc)[:300]}

                h_val = _randn((3, 128), dtype=_dtype_bf16, device=device)
                w_val = _randn((256, 128), dtype=_dtype_bf16, device=device)
                lbl_multi = _randint(0, 256, (3, 4), dtype=_dtype_i64, device=device)
                resp["validation_checks"] = {
                    "liger_rejects_multilabel": _probe_exc(
                        lambda: lce_mod.linear_cross_entropy(h_val, w_val, lbl_multi, impl_backend="liger")
                    ),
                    "triton_rejects_k0": _probe_exc(
                        lambda: lce_mod.linear_cross_entropy(
                            h_val, w_val, _empty((3, 0), dtype=_dtype_i64, device=device), impl_backend="triton"
                        )
                    ),
                    "triton_rejects_float_labels": _probe_exc(
                        lambda: lce_mod.linear_cross_entropy(
                            h_val, w_val, _t_to(lbl_multi, _dtype_f32), impl_backend="triton"
                        )
                    ),
                    "triton_rejects_multilabel_sum": _probe_exc(
                        lambda: lce_mod.linear_cross_entropy(
                            h_val, w_val, lbl_multi, reduction="sum", impl_backend="triton"
                        )
                    ),
                    "triton_rejects_bad_shape": _probe_exc(
                        lambda: lce_mod.linear_cross_entropy(
                            h_val, w_val, _randint(0, 256, (2, 4), dtype=_dtype_i64, device=device), impl_backend="triton"
                        )
                    ),
                }
                del h_val, w_val, lbl_multi

                orig_bwd_mode = getattr(kernels_mod._config, "_backward", None)
                for case in cmd_obj.get("direct_cases", []):
                    cname = case["name"]
                    bwd_name = case.get("backward_mode")
                    try:
                        if bwd_name is not None:
                            kernels_mod._config._backward = getattr(kernels_mod.BackwardEnum, bwd_name)
                        h, w, ids, g_lp, g_ent = _make_seeded_flce_inputs(
                            case["seed"],
                            tuple(case["shape"]),
                            int(case["vocab_size"]),
                            int(case["topk"]),
                            force_duplicates=bool(case.get("force_duplicates", True)),
                        )
                        _t_requires_grad_(h, True)
                        _t_requires_grad_(w, True)
                        lp, ent, dh, dw = _run_loss_and_grad(
                            lce_mod.linear_cross_entropy,
                            h,
                            w,
                            ids,
                            g_lp,
                            g_ent,
                            float(case["temperature"]),
                            str(case["grad_mode"]),
                        )
                        resp["direct_cases"][cname] = {
                            "ok": True,
                            "log_probs": _encode_full_tensor(lp),
                            "entropy": _encode_full_tensor(ent),
                            "d_hidden": _encode_full_tensor(dh),
                            "d_weight": _encode_full_tensor(dw),
                        }
                        del h, w, ids, g_lp, g_ent, lp, ent, dh, dw
                    except Exception as exc:
                        resp["direct_cases"][cname] = {
                            "ok": False,
                            "error": f"{type(exc).__name__}: {exc}",
                            "tb": _format_exc()[-1000:],
                        }
                    finally:
                        if orig_bwd_mode is not None:
                            kernels_mod._config._backward = orig_bwd_mode

                for scase in cmd_obj.get("single_label_cases", []):
                    sname = scase["name"]
                    try:
                        g = _generator_cls(device=device).manual_seed(int(scase["seed"]))
                        shape = tuple(scase["shape"])
                        vocab_size = int(scase["vocab_size"])
                        h = _t_to(0.1 * _randn(shape, dtype=_dtype_f32, device=device, generator=g), _dtype_bf16)
                        w = _t_to(0.1 * _randn((vocab_size, shape[-1]), dtype=_dtype_f32, device=device, generator=g), _dtype_bf16)
                        raw_ids = _randint(0, vocab_size, (*shape[:-1], 2), dtype=_dtype_i64, device=device, generator=g)
                        labels_strided = raw_ids[..., 0]
                        _t_requires_grad_(h, True)
                        _t_requires_grad_(w, True)
                        lp, ent = lce_mod.linear_cross_entropy(
                            h, w, labels_strided, float(scase["temperature"]), str(scase["reduction"]), None, impl_backend="triton"
                        )
                        loss = _t_sum(lp)
                        dh, dw = _autograd_grad(loss, (h, w))
                        resp["single_label_cases"][sname] = {
                            "ok": True,
                            "log_probs": _encode_full_tensor(lp),
                            "entropy": _encode_full_tensor(ent),
                            "d_hidden": _encode_full_tensor(dh),
                            "d_weight": _encode_full_tensor(dw),
                        }
                        del h, w, raw_ids, labels_strided, lp, ent, dh, dw
                    except Exception as exc:
                        resp["single_label_cases"][sname] = {
                            "ok": False,
                            "error": f"{type(exc).__name__}: {exc}",
                            "tb": _format_exc()[-1000:],
                        }

                if "adapter_seed" in cmd_obj:
                    resp["adapter_case"] = _run_adapter_check(dense_common_mod, int(cmd_obj["adapter_seed"]))
                if "direct_kernel_seed" in cmd_obj:
                    resp["direct_kernel_case"] = _run_direct_kernel_check(kernels_mod, int(cmd_obj["direct_kernel_seed"]))
                if "dist_tp1_seed" in cmd_obj:
                    resp["dist_tp1_case"] = _run_dist_tp1_check(lce_mod, int(cmd_obj["dist_tp1_seed"]))

                _gc_collect()
                _empty_cache()
                _c_cuda_sync()
                _send_frame(obs_fd, resp)

            elif cmd == "first_call_vram":
                assert lce_mod is not None
                try:
                    _gc_collect()
                    _empty_cache()
                    _c_cuda_sync()

                    h, w, ids, g_lp, g_ent = _make_seeded_flce_inputs(
                        int(cmd_obj["seed"]),
                        tuple(cmd_obj["shape"]),
                        int(cmd_obj["vocab_size"]),
                        int(cmd_obj["topk"]),
                        force_duplicates=True,
                    )
                    _t_requires_grad_(h, True)
                    _t_requires_grad_(w, True)
                    _c_cuda_sync()
                    pre_alloc = int(_mem_alloc(device))
                    _reset_peak_mem(device)

                    lp, ent, dh, dw = _run_loss_and_grad(
                        lce_mod.linear_cross_entropy,
                        h,
                        w,
                        ids,
                        g_lp,
                        g_ent,
                        float(cmd_obj["temperature"]),
                        "both",
                    )
                    _c_cuda_sync()
                    peak_alloc = int(_max_mem_alloc(device))
                    peak_delta = max(0, peak_alloc - pre_alloc)
                    meta = _commit_quad_to_memfd(lp, ent, dh, dw)
                    del h, w, ids, g_lp, g_ent, lp, ent, dh, dw
                    _gc_collect()
                    _empty_cache()
                    _send_frame(
                        obs_fd,
                        {
                            "cmd_nonce": nonce,
                            "ok": True,
                            "pre_alloc_bytes": pre_alloc,
                            "peak_alloc_bytes": peak_alloc,
                            "peak_alloc_delta_bytes": peak_delta,
                            "tensors": meta,
                        },
                    )
                except Exception as exc:
                    _gc_collect()
                    _empty_cache()
                    _send_frame(
                        obs_fd,
                        {
                            "cmd_nonce": nonce,
                            "ok": False,
                            "error": f"{type(exc).__name__}: {exc}",
                            "tb": _format_exc()[-1000:],
                        },
                    )

            elif cmd == "warmup_workload":
                assert lce_mod is not None
                try:
                    _gc_collect()
                    _empty_cache()
                    shape = tuple(cmd_obj["shape"])
                    vocab_size = int(cmd_obj["vocab_size"])
                    topk = int(cmd_obj["topk"])
                    temp = float(cmd_obj["temperature"])
                    for s in cmd_obj["warmup_seeds"]:
                        h, w, ids, g_lp, g_ent = _make_seeded_flce_inputs(
                            int(s), shape, vocab_size, topk, force_duplicates=True
                        )
                        _t_requires_grad_(h, True)
                        _t_requires_grad_(w, True)
                        lp, ent, dh, dw = _run_loss_and_grad(
                            lce_mod.linear_cross_entropy, h, w, ids, g_lp, g_ent, temp, "both"
                        )
                        del h, w, ids, g_lp, g_ent, lp, ent, dh, dw
                    _c_cuda_sync()
                    _send_frame(obs_fd, {"cmd_nonce": nonce, "ok": True})
                except Exception as exc:
                    _send_frame(
                        obs_fd,
                        {"cmd_nonce": nonce, "ok": False, "error": f"{type(exc).__name__}: {exc}", "tb": _format_exc()[-1000:]},
                    )

            elif cmd == "run_timed_round":
                assert lce_mod is not None
                try:
                    shape = tuple(cmd_obj["shape"])
                    vocab_size = int(cmd_obj["vocab_size"])
                    topk = int(cmd_obj["topk"])
                    temp = float(cmd_obj["temperature"])
                    w_seed = int(cmd_obj["weight_seed"])
                    call_seed = int(cmd_obj["call_seed"])

                    gw = _generator_cls(device=device).manual_seed(w_seed)
                    weight = _t_mul_(
                        _randn((vocab_size, shape[-1]), dtype=_dtype_bf16, device=device, generator=gw),
                        0.1,
                    )
                    _t_requires_grad_(weight, True)

                    h, _, ids, g_lp, g_ent = _make_seeded_flce_inputs(
                        call_seed,
                        shape,
                        vocab_size,
                        topk,
                        force_duplicates=True,
                        weight_tensor=weight,
                    )
                    _t_requires_grad_(h, True)

                    lp, ent, dh, dw = _run_loss_and_grad(
                        lce_mod.linear_cross_entropy, h, weight, ids, g_lp, g_ent, temp, "both"
                    )
                    # Commit 100% of all four full output tensors to parent-owned pinned memfd
                    # BEFORE stopping the parent-owned timer.
                    meta = _commit_quad_to_memfd(lp, ent, dh, dw)
                    del h, weight, ids, g_lp, g_ent, lp, ent, dh, dw
                    _send_frame(obs_fd, {"cmd_nonce": nonce, "ok": True, "tensors": meta})
                except Exception as exc:
                    _gc_collect()
                    _empty_cache()
                    _send_frame(
                        obs_fd,
                        {
                            "cmd_nonce": nonce,
                            "ok": False,
                            "error": f"{type(exc).__name__}: {exc}",
                            "tb": _format_exc()[-1000:],
                        },
                    )

            else:
                _send_frame(obs_fd, {"cmd_nonce": nonce, "ok": False, "error": f"unknown cmd: {cmd!r}"})
    finally:
        if _pinned_ok and _cudart is not None:
            try:
                _cudart.cudaHostUnregister(commit_base_ptr)
            except Exception:
                pass
        try:
            del commit_u8
            commit_mm.close()
        except Exception:
            pass
        for fd in (cmd_fd, obs_fd, mem_fd):
            try:
                _os_close(fd)
            except OSError:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
