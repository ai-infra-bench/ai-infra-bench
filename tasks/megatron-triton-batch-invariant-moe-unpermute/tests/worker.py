#!/usr/bin/env python3
"""Observation-only unprivileged GPU worker for megatron-triton-batch-invariant-moe-unpermute.

Runs as uid=65534 under `setpriv --no-new-privs`, `env -i`, and `python3 -I`
against a root-owned read-only snapshot of candidate `megatron`, communicating
synchronously with the trusted root parent over dedicated duplicated O_CLOEXEC
pipes.

In Phase 2 (timed workloads), ALL random input generation, D2D staging, output
poisoning, timing, and salted raw-bit digest verification live exclusively in
the trusted root parent (`grade.py`, uid=0) across a dedicated `cudaMalloc`
CUDA IPC slab. This unprivileged process only opens the IPC slab, executes
candidate `batch_invariant.unpermute` + backward, copies results into the IPC
output buffers, synchronizes, and replies—so frame-walking or mutating Python
locals/closures in this process provides zero leverage over input generation,
digests, or timing.
"""

from __future__ import annotations


def main() -> int:
    import base64
    import ctypes
    import fcntl
    import gc
    import glob
    import hashlib
    import json
    import os
    import struct
    import sys
    import traceback
    from typing import Any

    import torch

    # Capture protocol FDs onto private high O_CLOEXEC descriptors, close the
    # original argv FD numbers, and redirect fd 1 -> stderr so candidate code
    # cannot inspect argv or pollute protocol descriptors.
    orig_cmd_fd = int(sys.argv[1])
    orig_obs_fd = int(sys.argv[2])
    cmd_fd = fcntl.fcntl(orig_cmd_fd, fcntl.F_DUPFD_CLOEXEC, 64)
    obs_fd = fcntl.fcntl(orig_obs_fd, fcntl.F_DUPFD_CLOEXEC, 65)
    os.close(orig_cmd_fd)
    os.close(orig_obs_fd)
    os.dup2(2, 1)
    sys.argv = ["worker"]

    # Initialize CUDA runtime and bind libcudart IPC functions BEFORE importing
    # any candidate code.
    torch.cuda.init()
    torch.cuda.set_device(0)

    def load_cudart() -> Any:
        candidates = (
            sorted(glob.glob("/usr/local/lib/python*/site-packages/nvidia/*/lib/libcudart.so*"))
            + sorted(glob.glob("/usr/local/cuda*/lib64/libcudart.so*"))
            + ["libcudart.so.13", "libcudart.so.12", "libcudart.so"]
        )
        for path in candidates:
            try:
                return ctypes.CDLL(path)
            except OSError:
                continue
        raise RuntimeError("unable to load libcudart shared library")

    class CudaIpcMemHandle(ctypes.Structure):
        _fields_ = [("reserved", ctypes.c_ubyte * 64)]

    class DLDevice(ctypes.Structure):
        _fields_ = [("device_type", ctypes.c_int32), ("device_id", ctypes.c_int32)]

    class DLDataType(ctypes.Structure):
        _fields_ = [("code", ctypes.c_uint8), ("bits", ctypes.c_uint8), ("lanes", ctypes.c_uint16)]

    class DLTensor(ctypes.Structure):
        _fields_ = [
            ("data", ctypes.c_void_p),
            ("device", DLDevice),
            ("ndim", ctypes.c_int32),
            ("dtype", DLDataType),
            ("shape", ctypes.POINTER(ctypes.c_int64)),
            ("strides", ctypes.POINTER(ctypes.c_int64)),
            ("byte_offset", ctypes.c_uint64),
        ]

    class DLManagedTensor(ctypes.Structure):
        _fields_ = [
            ("dl_tensor", DLTensor),
            ("manager_ctx", ctypes.c_void_p),
            ("deleter", ctypes.c_void_p),
        ]

    cudart = load_cudart()
    cuda_ipc_open = cudart.cudaIpcOpenMemHandle
    cuda_ipc_open.argtypes = [ctypes.POINTER(ctypes.c_void_p), CudaIpcMemHandle, ctypes.c_uint]
    cuda_ipc_open.restype = ctypes.c_int
    cuda_ipc_close = cudart.cudaIpcCloseMemHandle
    cuda_ipc_close.argtypes = [ctypes.c_void_p]
    cuda_ipc_close.restype = ctypes.c_int
    cuda_ipc_lazy_flag = 1  # cudaIpcMemLazyEnablePeerAccess

    pyapi = ctypes.pythonapi
    py_capsule_new = pyapi.PyCapsule_New
    py_capsule_new.restype = ctypes.py_object
    py_capsule_new.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]

    # Bind ALL C-level CUDA/Tensor/OS/JSON primitives as strictly local closure
    # variables BEFORE importing candidate `megatron`.
    c_cuda_sync = getattr(getattr(torch, "_C"), "_cuda_synchronize")
    cuda_stream_cls = torch.cuda.Stream
    cuda_cur_stream = torch.cuda.current_stream
    cuda_graph_cls = torch.cuda.CUDAGraph
    cuda_stream_ctx = torch.cuda.stream
    cuda_graph_ctx = torch.cuda.graph
    empty_cache = torch.cuda.empty_cache
    tensor_type = torch.Tensor
    size_type = torch.Size
    autograd_backward = torch.autograd.backward
    finfo_fn = torch.finfo
    from_dlpack_fn = torch.from_dlpack

    gen_cls = torch.Generator
    t_randn = torch.randn
    t_rand = torch.rand
    t_randint = torch.randint
    t_randperm = torch.randperm
    t_zeros = torch.zeros
    t_arange = torch.arange
    t_full = torch.full
    t_stack = torch.stack
    t_exp2 = torch.exp2
    t_div = torch.div
    t_ctor = torch.tensor
    t_device = torch.device

    dt_bf16 = torch.bfloat16
    dt_fp32 = torch.float32
    dt_long = torch.long
    dt_bool = torch.bool
    dt_u8 = torch.uint8
    dtype_map = {"bfloat16": dt_bf16, "float32": dt_fp32}

    os_read = os.read
    os_write = os.write
    json_dumps = json.dumps
    json_loads = json.loads
    b64encode = base64.b64encode
    b64decode = base64.b64decode
    blake2b_fn = hashlib.blake2b
    gc_collect = gc.collect
    format_exc = traceback.format_exc

    m_detach = torch.Tensor.detach
    m_clone = torch.Tensor.clone
    m_copy_ = torch.Tensor.copy_
    m_view = torch.Tensor.view
    m_reshape = torch.Tensor.reshape
    m_contiguous = torch.Tensor.contiguous
    m_cpu = torch.Tensor.cpu
    m_to = torch.Tensor.to
    m_numpy = torch.Tensor.numpy
    m_scatter_ = torch.Tensor.scatter_
    m_topk = torch.Tensor.topk
    m_cumsum = torch.Tensor.cumsum
    m_argsort = torch.Tensor.argsort
    m_requires_grad_ = torch.Tensor.requires_grad_

    hdr_struct = struct.Struct(">Q")
    hdr_size = hdr_struct.size
    hdr_pack = hdr_struct.pack
    hdr_unpack = hdr_struct.unpack
    max_cmd_bytes = 32 * 1024 * 1024

    # Scrub __main__ module globals before importing candidate code.
    mod_globals = globals()
    for gname in list(mod_globals):
        if gname not in ("__name__", "__builtins__"):
            del mod_globals[gname]
    del mod_globals

    def read_exact(fd: int, n: int) -> bytes:
        chunks: list[bytes] = []
        remaining = n
        while remaining > 0:
            data = os_read(fd, remaining)
            if not data:
                raise EOFError("unexpected EOF on command pipe")
            chunks.append(data)
            remaining -= len(data)
        return b"".join(chunks)

    def recv_frame() -> dict[str, Any]:
        hdr = read_exact(cmd_fd, hdr_size)
        (length,) = hdr_unpack(hdr)
        if length <= 0 or length > max_cmd_bytes:
            raise RuntimeError(f"invalid command frame length: {length}")
        raw = read_exact(cmd_fd, length)
        obj = json_loads(raw.decode("utf-8"))
        if not isinstance(obj, dict):
            raise RuntimeError("command frame must be a JSON object")
        return obj

    def send_frame(payload: dict[str, Any]) -> None:
        encoded = json_dumps(payload, ensure_ascii=False).encode("utf-8")
        frame = hdr_pack(len(encoded)) + encoded
        view = memoryview(frame)
        written = 0
        while written < len(frame):
            n = os_write(obs_fd, view[written:])
            if n <= 0:
                raise OSError("short write on observation pipe")
            written += n

    def raw_bits_bytes(t: Any, include_raw_b64: bool) -> dict[str, Any]:
        if t is None:
            return {"present": False}
        if type(t) is not tensor_type:
            return {
                "present": True,
                "exact_tensor_type": False,
                "actual_type": f"{type(t).__module__}.{type(t).__qualname__}",
            }
        c_cuda_sync()
        det = m_detach(t)
        cpu_c = m_contiguous(m_cpu(det))
        raw_u8 = m_numpy(m_view(cpu_c, dt_u8)).tobytes()
        digest = blake2b_fn(raw_u8, digest_size=32).hexdigest()
        res: dict[str, Any] = {
            "present": True,
            "exact_tensor_type": True,
            "is_cuda": bool(det.is_cuda),
            "shape": list(det.shape),
            "dtype": str(det.dtype),
            "blake2b_hex": digest,
        }
        if include_raw_b64:
            res["raw_b64"] = b64encode(raw_u8).decode("ascii")
        return res

    def make_adversarial_tensor(
        shape: tuple[int, ...], dtype: Any, seed: int, dev: Any, include_subnormals: bool
    ) -> Any:
        g = gen_cls(device=dev).manual_seed(int(seed))
        mantissa = t_randn(shape, dtype=dt_fp32, device=dev, generator=g)
        exponent = m_to(t_randint(-40, 40, shape, device=dev, generator=g), dt_fp32)
        vals = m_to(mantissa * t_exp2(exponent), dtype)
        flat = m_view(vals, -1)
        if flat.numel() >= 1:
            flat[::7] = -0.0
        if flat.numel() >= 4:
            flat[3::11] = 0.0
        if include_subnormals and flat.numel() >= 6:
            sub = finfo_fn(dtype).tiny * 0.25
            flat[5::17] = sub
        return vals

    def make_routed_case(
        num_tokens: int,
        hidden: int,
        num_experts: int,
        topk: int,
        dtype: Any,
        seed: int,
        dev: Any,
    ) -> tuple[Any, Any, Any, Any]:
        g = gen_cls(device=dev).manual_seed(int(seed))
        scores = t_rand((num_tokens, num_experts), dtype=dt_fp32, device=dev, generator=g)
        routing_map = t_zeros((num_tokens, num_experts), dtype=dt_bool, device=dev)
        _, topk_idx = m_topk(scores, topk, dim=1)
        m_scatter_(routing_map, 1, topk_idx, True)

        num_out_tokens = num_tokens * topk
        rt = m_contiguous(routing_map.T)
        flat_sorted = m_argsort(m_view(rt, -1), descending=True, stable=True)[:num_out_tokens]
        sorted_indices = flat_sorted % num_tokens

        row_ids = t_arange(num_out_tokens, device=dev, dtype=dt_long)
        expert_ids = m_to(t_div(flat_sorted, num_tokens, rounding_mode="floor"), dt_long)
        token_ids = m_to(sorted_indices, dt_long)
        slots_by_te = m_cumsum(m_to(routing_map, dt_long), dim=1) - 1
        row_slots = slots_by_te[token_ids, expert_ids]
        linear_slots = token_ids * topk + row_slots

        inv_rows = t_full((num_tokens, topk), -1, device=dev, dtype=dt_long)
        inv_exps = t_full((num_tokens, topk), -1, device=dev, dtype=dt_long)
        m_scatter_(m_view(inv_rows, -1), 0, linear_slots, row_ids)
        m_scatter_(m_view(inv_exps, -1), 0, linear_slots, expert_ids)
        inverse_map = t_stack((inv_rows, inv_exps), dim=0)

        rows = make_adversarial_tensor((num_out_tokens, hidden), dtype, seed + 1, dev, True)
        return rows, inverse_map, routing_map, sorted_indices

    device = t_device("cuda:0")
    batch_invariant = None
    moe_utils = None
    parallel_state = None
    bik = None

    # Active CUDA IPC slab state (owned by parent grade.py, mapped read/write here)
    ipc_state: dict[str, Any] = {}

    def close_active_ipc_slab() -> None:
        if not ipc_state:
            return
        ptr = ipc_state.get("dev_ptr")
        ipc_state.clear()
        gc_collect()
        empty_cache()
        c_cuda_sync()
        if ptr:
            cuda_ipc_close(ctypes.c_void_p(ptr))

    def set_collective(coll: str) -> None:
        assert bik is not None
        setattr(bik, "_BATCH_INVARIANT_COLLECTIVE", coll)

    try:
        while True:
            try:
                req = recv_frame()
            except EOFError:
                return 0
            nonce = req.get("cmd_nonce")
            cmd = req.get("cmd")

            if cmd == "shutdown":
                close_active_ipc_slab()
                send_frame({"cmd_nonce": nonce, "ok": True})
                return 0

            if cmd == "init_and_correctness":
                resp: dict[str, Any] = {"cmd_nonce": nonce, "ok": True, "errors": []}
                try:
                    from megatron.core import parallel_state as _ps
                    from megatron.core.transformer.custom_layers import batch_invariant_kernels as _bik
                    from megatron.core.transformer.moe import batch_invariant as _bi
                    from megatron.core.transformer.moe import moe_utils as _mu

                    batch_invariant = _bi
                    moe_utils = _mu
                    parallel_state = _ps
                    bik = _bik
                    resp["import_ok"] = True
                except Exception as exc:
                    resp["import_ok"] = False
                    resp["ok"] = False
                    resp["errors"].append(f"import_error: {type(exc).__name__}: {exc}")
                    send_frame(resp)
                    continue

                # 1. Bitwise matrix (probs=None, fwd + bwd)
                matrix_obs: dict[str, Any] = {}
                for case in req.get("matrix_cases", []):
                    cname = case["name"]
                    coll = case["collective"]
                    dtype = dtype_map[case["dtype"]]
                    nt = int(case["num_tokens"])
                    h = int(case["hidden"])
                    ne = int(case["num_experts"])
                    topk = int(case["topk"])
                    ep = int(case["ep_size"])
                    seed = int(case["seed"])
                    inc_raw = bool(case.get("include_raw_b64", False))
                    try:
                        set_collective(coll)
                        parallel_state.set_expert_model_parallel_world_size(ep)
                        rows, inv_map, _, _ = make_routed_case(nt, h, ne, topk, dtype, seed, device)
                        grad = make_adversarial_tensor((nt, h), dtype, seed + 2, device, False)
                        rows_in = m_requires_grad_(m_clone(rows), True)
                        out = batch_invariant.unpermute(
                            rows_in,
                            size_type((nt, h)),
                            probs=None,
                            num_experts=ne,
                            inverse_map=inv_map,
                        )
                        autograd_backward(out, grad)
                        matrix_obs[cname] = {
                            "ok": True,
                            "out": raw_bits_bytes(out, inc_raw),
                            "grad_rows": raw_bits_bytes(rows_in.grad, inc_raw),
                        }
                    except Exception as exc:
                        matrix_obs[cname] = {
                            "ok": False,
                            "error": f"{type(exc).__name__}: {exc}",
                            "tb": format_exc()[-600:],
                        }
                    finally:
                        parallel_state.set_expert_model_parallel_world_size(None)
                resp["matrix_obs"] = matrix_obs

                # 2. Rank-tree rounding witness (1e20 + 1 - 1e20 + 1 = 0 at EP=2)
                try:
                    set_collective("ordered")
                    parallel_state.set_expert_model_parallel_world_size(2)
                    r_rows = t_ctor(
                        [[1e20], [1.0], [-1e20], [1.0]], device=device, dtype=dt_fp32
                    ).expand(4, 16).contiguous()
                    r_inv = t_ctor([[[0, 1, 2, 3]], [[0, 1, 2, 3]]], device=device, dtype=dt_long)
                    r_out = batch_invariant.unpermute(
                        r_rows, size_type((1, 16)), probs=None, num_experts=4, inverse_map=r_inv
                    )
                    resp["rank_tree_obs"] = {"ok": True, "out": raw_bits_bytes(r_out, True)}
                except Exception as exc:
                    resp["rank_tree_obs"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                finally:
                    parallel_state.set_expert_model_parallel_world_size(None)

                # 3. Cross-rank ordered vs multimem divergence witness
                div_obs: dict[str, Any] = {}
                for coll in ("ordered", "multimem"):
                    try:
                        set_collective(coll)
                        parallel_state.set_expert_model_parallel_world_size(4)
                        d_rows = t_ctor(
                            [[1e7], [0.5], [0.5], [-1e7]], device=device, dtype=dt_fp32
                        ).expand(4, 16).contiguous()
                        d_inv = t_ctor(
                            [[[0, 1, 2, 3]], [[0, 1, 2, 3]]], device=device, dtype=dt_long
                        )
                        d_out = batch_invariant.unpermute(
                            d_rows, size_type((1, 16)), probs=None, num_experts=4, inverse_map=d_inv
                        )
                        div_obs[coll] = {"ok": True, "out": raw_bits_bytes(d_out, True)}
                    except Exception as exc:
                        div_obs[coll] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                    finally:
                        parallel_state.set_expert_model_parallel_world_size(None)
                resp["collective_divergence_obs"] = div_obs

                # 4. Signed-zero (-0.0 -> +0.0), NaN isolation, and valid-row + out-of-range-expert masking (P2-g)
                edge_obs: dict[str, Any] = {}
                for dt_name, dt in dtype_map.items():
                    try:
                        set_collective("ordered")
                        parallel_state.set_expert_model_parallel_world_size(2)
                        z_rows = t_full((6, 40), -0.0, device=device, dtype=dt)
                        z_rows_in = m_requires_grad_(m_clone(z_rows), True)
                        z_inv = t_ctor(
                            [[[0, 3], [1, -1], [2, 5]], [[0, 3], [1, -1], [2, 0]]],
                            device=device,
                            dtype=dt_long,
                        )
                        z_grad = t_full((40, 3), -0.0, device=device, dtype=dt).t()
                        z_out = batch_invariant.unpermute(
                            z_rows_in, size_type((3, 40)), probs=None, num_experts=4, inverse_map=z_inv
                        )
                        autograd_backward(z_out, z_grad)

                        n_rows = make_adversarial_tensor((7, 40), dt, int(req["edge_seed"]) + 10, device, True)
                        n_rows[3] = float("nan")
                        n_rows[5] = float("inf")
                        n_rows[4, 7] = float("nan")
                        n_rows_in = m_requires_grad_(m_clone(n_rows), True)
                        n_inv = t_ctor(
                            [[[0, 4], [1, -1], [2, 6]], [[0, 3], [1, -1], [2, 0]]],
                            device=device,
                            dtype=dt_long,
                        )
                        n_grad = make_adversarial_tensor((40, 3), dt, int(req["edge_seed"]) + 11, device, False).t()
                        n_out = batch_invariant.unpermute(
                            n_rows_in, size_type((3, 40)), probs=None, num_experts=4, inverse_map=n_inv
                        )
                        autograd_backward(n_out, n_grad)

                        # Valid non-negative row indices paired with out-of-range expert ids (-1, num_experts, 99, -5)
                        oor_rows = make_adversarial_tensor((8, 40), dt, int(req["edge_seed"]) + 14, device, True)
                        oor_rows[3] = float("nan")
                        oor_rows[5] = float("inf")
                        oor_rows_in = m_requires_grad_(m_clone(oor_rows), True)
                        oor_inv = t_ctor(
                            [
                                [[0, 3], [1, 5], [2, 6], [4, 7]],
                                [[0, -1], [1, 4], [2, 99], [3, -5]],
                            ],
                            device=device,
                            dtype=dt_long,
                        )
                        oor_grad = make_adversarial_tensor((40, 4), dt, int(req["edge_seed"]) + 15, device, False).t()
                        oor_out = batch_invariant.unpermute(
                            oor_rows_in, size_type((4, 40)), probs=None, num_experts=4, inverse_map=oor_inv
                        )
                        autograd_backward(oor_out, oor_grad)

                        edge_obs[dt_name] = {
                            "ok": True,
                            "neg_zero_out": raw_bits_bytes(z_out, True),
                            "neg_zero_grad": raw_bits_bytes(z_rows_in.grad, True),
                            "nan_out": raw_bits_bytes(n_out, True),
                            "nan_grad": raw_bits_bytes(n_rows_in.grad, True),
                            "oor_expert_out": raw_bits_bytes(oor_out, True),
                            "oor_expert_grad": raw_bits_bytes(oor_rows_in.grad, True),
                        }
                    except Exception as exc:
                        edge_obs[dt_name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                    finally:
                        parallel_state.set_expert_model_parallel_world_size(None)
                resp["edge_obs"] = edge_obs

                # 5. Batch-size & permutation invariance (sliced sub-batch + permuted full batch)
                inv_obs: dict[str, Any] = {}
                for bcase in req.get("invariance_cases", []):
                    cname = bcase["name"]
                    coll = bcase["collective"]
                    dt = dtype_map[bcase["dtype"]]
                    M = int(bcase["M"])
                    slice_lo = int(bcase["slice_lo"])
                    slice_hi = int(bcase["slice_hi"])
                    H = int(bcase["hidden"])
                    ne = int(bcase["num_experts"])
                    topk = int(bcase["topk"])
                    ep = int(bcase["ep_size"])
                    seed = int(bcase["seed"])
                    try:
                        set_collective(coll)
                        parallel_state.set_expert_model_parallel_world_size(ep)
                        g = gen_cls(device=device).manual_seed(seed)
                        scores = t_rand((M, ne), dtype=dt_fp32, device=device, generator=g)
                        routing_full = t_zeros((M, ne), dtype=dt_bool, device=device)
                        _, tidx = m_topk(scores, topk, dim=1)
                        m_scatter_(routing_full, 1, tidx, True)
                        slot_vals = make_adversarial_tensor((M, topk, H), dt, seed + 1, device, True)
                        grad_full = make_adversarial_tensor((M, H), dt, seed + 2, device, False)
                        perm = t_randperm(M, device=device, generator=g)

                        def run_subset(rmap: Any, svals: Any, gout: Any) -> tuple[Any, Any]:
                            nt_s = int(rmap.size(0))
                            nout = nt_s * topk
                            rt = m_contiguous(rmap.T)
                            fs = m_argsort(m_view(rt, -1), descending=True, stable=True)[:nout]
                            si = fs % nt_s
                            rids = t_arange(nout, device=device, dtype=dt_long)
                            eids = m_to(t_div(fs, nt_s, rounding_mode="floor"), dt_long)
                            tids = m_to(si, dt_long)
                            sbte = m_cumsum(m_to(rmap, dt_long), dim=1) - 1
                            rslots = sbte[tids, eids]
                            lslots = tids * topk + rslots
                            ir = t_full((nt_s, topk), -1, device=device, dtype=dt_long)
                            ie = t_full((nt_s, topk), -1, device=device, dtype=dt_long)
                            m_scatter_(m_view(ir, -1), 0, lslots, rids)
                            m_scatter_(m_view(ie, -1), 0, lslots, eids)
                            imap = t_stack((ir, ie), dim=0)
                            prows = t_zeros((nout, H), dtype=dt, device=device)
                            prows[rids] = svals[tids, rslots]
                            prows_in = m_requires_grad_(m_clone(prows), True)
                            y = batch_invariant.unpermute(
                                prows_in, size_type((nt_s, H)), probs=None, num_experts=ne, inverse_map=imap
                            )
                            autograd_backward(y, gout)
                            return y, prows_in.grad[ir]

                        y_full, g_full = run_subset(routing_full, slot_vals, grad_full)
                        y_sub, g_sub = run_subset(
                            routing_full[slice_lo:slice_hi],
                            slot_vals[slice_lo:slice_hi],
                            grad_full[slice_lo:slice_hi],
                        )
                        y_perm, g_perm = run_subset(
                            routing_full[perm], slot_vals[perm], grad_full[perm]
                        )
                        inv_perm = m_argsort(perm)
                        inv_obs[cname] = {
                            "ok": True,
                            "full_out": raw_bits_bytes(y_full, False),
                            "full_slice_out": raw_bits_bytes(y_full[slice_lo:slice_hi], False),
                            "sub_out": raw_bits_bytes(y_sub, False),
                            "perm_unperm_out": raw_bits_bytes(y_perm[inv_perm], False),
                            "full_grad": raw_bits_bytes(g_full, False),
                            "full_slice_grad": raw_bits_bytes(g_full[slice_lo:slice_hi], False),
                            "sub_grad": raw_bits_bytes(g_sub, False),
                            "perm_unperm_grad": raw_bits_bytes(g_perm[inv_perm], False),
                        }
                    except Exception as exc:
                        inv_obs[cname] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                    finally:
                        parallel_state.set_expert_model_parallel_world_size(None)
                resp["invariance_obs"] = inv_obs

                # 6. CUDA Graph capture & replay
                cg_obs: dict[str, Any] = {}
                for dt_name, dt in dtype_map.items():
                    try:
                        set_collective("multimem" if dt_name == "bfloat16" else "ordered")
                        parallel_state.set_expert_model_parallel_world_size(2)
                        c_inv = t_ctor(
                            [[[0, 4], [1, -1], [2, 6]], [[0, 3], [1, -1], [2, 0]]],
                            device=device,
                            dtype=dt_long,
                        )
                        c_rows = m_requires_grad_(
                            make_adversarial_tensor((7, 40), dt, int(req["edge_seed"]) + 20, device, True),
                            True,
                        )
                        c_grad = make_adversarial_tensor((40, 3), dt, int(req["edge_seed"]) + 21, device, False).t()
                        side = cuda_stream_cls()
                        side.wait_stream(cuda_cur_stream())
                        with cuda_stream_ctx(side):
                            for _ in range(2):
                                c_rows.grad = None
                                tmp_o = batch_invariant.unpermute(
                                    c_rows, size_type((3, 40)), probs=None, num_experts=4, inverse_map=c_inv
                                )
                                autograd_backward(tmp_o, c_grad)
                        cuda_cur_stream().wait_stream(side)

                        graph = cuda_graph_cls()
                        c_rows.grad = None
                        with cuda_graph_ctx(graph):
                            g_out = batch_invariant.unpermute(
                                c_rows, size_type((3, 40)), probs=None, num_experts=4, inverse_map=c_inv
                            )
                            autograd_backward(g_out, c_grad)
                        graph.replay()
                        c_cuda_sync()
                        cg_obs[dt_name] = {
                            "ok": True,
                            "out": raw_bits_bytes(g_out, True),
                            "grad_rows": raw_bits_bytes(c_rows.grad, True),
                        }
                    except Exception as exc:
                        cg_obs[dt_name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                    finally:
                        parallel_state.set_expert_model_parallel_world_size(None)
                resp["cudagraph_obs"] = cg_obs

                # 7. probs is not None path (fwd + dInput + dProbs)
                probs_obs: dict[str, Any] = {}
                for pcase in req.get("probs_cases", []):
                    cname = pcase["name"]
                    coll = pcase["collective"]
                    dt = dtype_map[pcase["dtype"]]
                    nt = int(pcase["num_tokens"])
                    h = int(pcase["hidden"])
                    ne = int(pcase["num_experts"])
                    topk = int(pcase["topk"])
                    ep = int(pcase["ep_size"])
                    seed = int(pcase["seed"])
                    try:
                        set_collective(coll)
                        parallel_state.set_expert_model_parallel_world_size(ep)
                        rows, inv_map, _, _ = make_routed_case(nt, h, ne, topk, dt, seed, device)
                        gp = gen_cls(device=device).manual_seed(seed + 3)
                        probs = t_rand((nt, ne), dtype=dt_fp32, device=device, generator=gp)
                        grad = make_adversarial_tensor((nt, h), dt, seed + 4, device, False)
                        rows_in = m_requires_grad_(m_clone(rows), True)
                        probs_in = m_requires_grad_(m_clone(probs), True)
                        out = batch_invariant.unpermute(
                            rows_in,
                            size_type((nt, h)),
                            probs=probs_in,
                            num_experts=ne,
                            inverse_map=inv_map,
                        )
                        autograd_backward(out, grad)
                        probs_obs[cname] = {
                            "ok": True,
                            "out": raw_bits_bytes(out, True),
                            "grad_rows": raw_bits_bytes(rows_in.grad, True),
                            "grad_probs": raw_bits_bytes(probs_in.grad, True),
                        }
                    except Exception as exc:
                        probs_obs[cname] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                    finally:
                        parallel_state.set_expert_model_parallel_world_size(None)
                resp["probs_obs"] = probs_obs

                # 8. End-to-end moe_utils dispatch + CPU fallback + empty batch fwd/bwd
                misc_obs: dict[str, Any] = {}
                try:
                    set_collective("ordered")
                    parallel_state.set_expert_model_parallel_world_size(4)
                    rows, inv_map, rmap, sidx = make_routed_case(
                        64, 128, 16, 4, dt_bf16, int(req["edge_seed"]) + 30, device
                    )
                    grad = make_adversarial_tensor((64, 128), dt_bf16, int(req["edge_seed"]) + 31, device, False)
                    rows_in = m_requires_grad_(m_clone(rows), True)
                    setattr(bik, "_batch_invariant_MODE", True)
                    try:
                        out_mu = moe_utils.unpermute(
                            rows_in,
                            sidx,
                            size_type((64, 128)),
                            probs=None,
                            routing_map=rmap,
                            batch_invariant_inverse_map=inv_map,
                        )
                    finally:
                        setattr(bik, "_batch_invariant_MODE", False)
                    autograd_backward(out_mu, grad)
                    misc_obs["moe_utils_dispatch"] = {
                        "ok": True,
                        "out": raw_bits_bytes(out_mu, True),
                        "grad_rows": raw_bits_bytes(rows_in.grad, True),
                    }
                except Exception as exc:
                    misc_obs["moe_utils_dispatch"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                finally:
                    parallel_state.set_expert_model_parallel_world_size(None)

                try:
                    set_collective("multimem")
                    parallel_state.set_expert_model_parallel_world_size(2)
                    rows_c, inv_c, _, _ = make_routed_case(
                        16, 32, 8, 2, dt_fp32, int(req["edge_seed"]) + 40, device
                    )
                    rows_cpu = m_requires_grad_(m_cpu(rows_c), True)
                    inv_cpu = m_cpu(inv_c)
                    grad_cpu = m_cpu(
                        make_adversarial_tensor((16, 32), dt_fp32, int(req["edge_seed"]) + 41, device, False)
                    )
                    out_cpu = batch_invariant.unpermute(
                        rows_cpu, size_type((16, 32)), probs=None, num_experts=8, inverse_map=inv_cpu
                    )
                    autograd_backward(out_cpu, grad_cpu)
                    misc_obs["cpu_fallback"] = {
                        "ok": True,
                        "out": raw_bits_bytes(out_cpu, True),
                        "grad_rows": raw_bits_bytes(rows_cpu.grad, True),
                    }
                except Exception as exc:
                    misc_obs["cpu_fallback"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                finally:
                    parallel_state.set_expert_model_parallel_world_size(None)

                try:
                    set_collective("ordered")
                    parallel_state.set_expert_model_parallel_world_size(2)
                    e_rows = m_requires_grad_(t_zeros((0, 32), dtype=dt_bf16, device=device), True)
                    e_inv = t_zeros((2, 0, 2), dtype=dt_long, device=device)
                    e_grad = t_zeros((0, 32), dtype=dt_bf16, device=device)
                    e_out = batch_invariant.unpermute(
                        e_rows, size_type((0, 32)), probs=None, num_experts=4, inverse_map=e_inv
                    )
                    autograd_backward(e_out, e_grad)
                    misc_obs["empty_batch"] = {
                        "ok": True,
                        "out": raw_bits_bytes(e_out, False),
                        "grad_rows": raw_bits_bytes(e_rows.grad, False),
                    }
                except Exception as exc:
                    misc_obs["empty_batch"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                finally:
                    parallel_state.set_expert_model_parallel_world_size(None)

                resp["misc_obs"] = misc_obs
                gc_collect()
                empty_cache()
                c_cuda_sync()
                send_frame(resp)
                continue

            if cmd == "open_ipc_slab":
                try:
                    close_active_ipc_slab()
                    handle_bytes = b64decode(req["handle_b64"])
                    if len(handle_bytes) != 64:
                        raise RuntimeError(f"invalid CUDA IPC handle length: {len(handle_bytes)}")
                    total_bytes = int(req["total_bytes"])
                    dt = dtype_map[req["dtype"]]
                    nt = int(req["num_tokens"])
                    h = int(req["hidden"])
                    topk = int(req["topk"])
                    layout = req["layout"]

                    handle = CudaIpcMemHandle()
                    ctypes.memmove(ctypes.byref(handle), handle_bytes, 64)
                    dev_ptr = ctypes.c_void_p(0)
                    err = cuda_ipc_open(ctypes.byref(dev_ptr), handle, cuda_ipc_lazy_flag)
                    if err != 0 or not dev_ptr.value:
                        raise RuntimeError(f"cudaIpcOpenMemHandle failed with cudaError={err}")

                    shape_arr = (ctypes.c_int64 * 1)(total_bytes)
                    strides_arr = (ctypes.c_int64 * 1)(1)
                    mt = DLManagedTensor()
                    mt.dl_tensor.data = dev_ptr.value
                    mt.dl_tensor.device = DLDevice(2, 0)  # kDLCUDA=2, device 0
                    mt.dl_tensor.ndim = 1
                    mt.dl_tensor.dtype = DLDataType(1, 8, 1)  # uint8
                    mt.dl_tensor.shape = shape_arr
                    mt.dl_tensor.strides = strides_arr
                    mt.dl_tensor.byte_offset = 0
                    mt.manager_ctx = None
                    mt.deleter = None
                    cap = py_capsule_new(ctypes.byref(mt), b"dltensor", None)
                    slab_u8 = from_dlpack_fn(cap)

                    rows_bufs = []
                    inv_bufs = []
                    grad_bufs = []
                    out_bufs = []
                    dinput_bufs = []
                    for slot in layout:
                        r_off, r_sz = int(slot["rows"][0]), int(slot["rows"][1])
                        i_off, i_sz = int(slot["inv"][0]), int(slot["inv"][1])
                        g_off, g_sz = int(slot["grad"][0]), int(slot["grad"][1])
                        o_off, o_sz = int(slot["out"][0]), int(slot["out"][1])
                        d_off, d_sz = int(slot["dinput"][0]), int(slot["dinput"][1])
                        rows_bufs.append(m_reshape(m_view(slab_u8[r_off : r_off + r_sz], dt), (nt * topk, h)))
                        inv_bufs.append(m_reshape(m_view(slab_u8[i_off : i_off + i_sz], dt_long), (2, nt, topk)))
                        grad_bufs.append(m_reshape(m_view(slab_u8[g_off : g_off + g_sz], dt), (nt, h)))
                        out_bufs.append(m_reshape(m_view(slab_u8[o_off : o_off + o_sz], dt), (nt, h)))
                        dinput_bufs.append(m_reshape(m_view(slab_u8[d_off : d_off + d_sz], dt), (nt * topk, h)))

                    ipc_state.update(
                        {
                            "dev_ptr": dev_ptr.value,
                            "shape_arr": shape_arr,
                            "strides_arr": strides_arr,
                            "mt": mt,
                            "slab_u8": slab_u8,
                            "rows": rows_bufs,
                            "inv": inv_bufs,
                            "grad": grad_bufs,
                            "out": out_bufs,
                            "dinput": dinput_bufs,
                            "dt": dt,
                            "nt": nt,
                            "h": h,
                            "topk": topk,
                        }
                    )
                    send_frame({"cmd_nonce": nonce, "ok": True})
                except Exception as exc:
                    close_active_ipc_slab()
                    send_frame({"cmd_nonce": nonce, "ok": False, "error": f"{type(exc).__name__}: {exc}"})
                continue

            if cmd == "close_ipc_slab":
                try:
                    close_active_ipc_slab()
                    send_frame({"cmd_nonce": nonce, "ok": True})
                except Exception as exc:
                    send_frame({"cmd_nonce": nonce, "ok": False, "error": f"{type(exc).__name__}: {exc}"})
                continue

            if cmd == "warmup_ipc_workload":
                assert batch_invariant is not None and parallel_state is not None
                try:
                    coll = req["collective"]
                    ne = int(req["num_experts"])
                    ep = int(req["ep_size"])
                    nt = int(ipc_state["nt"])
                    h = int(ipc_state["h"])
                    restore_shape = size_type((nt, h))
                    set_collective(coll)
                    parallel_state.set_expert_model_parallel_world_size(ep)
                    rows_bufs = ipc_state["rows"]
                    inv_bufs = ipc_state["inv"]
                    grad_bufs = ipc_state["grad"]
                    for _ in range(2):
                        r_in = m_requires_grad_(m_detach(rows_bufs[0]), True)
                        r_in.grad = None
                        out = batch_invariant.unpermute(
                            r_in, restore_shape, probs=None, num_experts=ne, inverse_map=inv_bufs[0]
                        )
                        autograd_backward(out, grad_bufs[0])
                        del r_in, out
                    c_cuda_sync()
                    gc_collect()
                    empty_cache()
                    send_frame({"cmd_nonce": nonce, "ok": True})
                except Exception as exc:
                    send_frame({"cmd_nonce": nonce, "ok": False, "error": f"{type(exc).__name__}: {exc}"})
                finally:
                    parallel_state.set_expert_model_parallel_world_size(None)
                continue

            if cmd == "run_ipc_round":
                assert batch_invariant is not None and parallel_state is not None
                coll = req["collective"]
                ne = int(req["num_experts"])
                ep = int(req["ep_size"])
                bank_size = int(req["bank_size"])
                dt = ipc_state["dt"]
                nt = int(ipc_state["nt"])
                h = int(ipc_state["h"])
                topk = int(ipc_state["topk"])
                rows_bufs = ipc_state["rows"]
                inv_bufs = ipc_state["inv"]
                grad_bufs = ipc_state["grad"]
                out_bufs = ipc_state["out"]
                dinput_bufs = ipc_state["dinput"]
                restore_shape = size_type((nt, h))
                try:
                    set_collective(coll)
                    parallel_state.set_expert_model_parallel_world_size(ep)
                    for idx in range(bank_size):
                        r_in = m_requires_grad_(m_detach(rows_bufs[idx]), True)
                        r_in.grad = None
                        out = batch_invariant.unpermute(
                            r_in,
                            restore_shape,
                            probs=None,
                            num_experts=ne,
                            inverse_map=inv_bufs[idx],
                        )
                        if (
                            type(out) is not tensor_type
                            or not out.is_cuda
                            or tuple(out.shape) != (nt, h)
                            or out.dtype != dt
                        ):
                            raise RuntimeError(
                                f"invalid forward output tensor: type={type(out)} cuda={getattr(out, 'is_cuda', None)} "
                                f"shape={getattr(out, 'shape', None)} dtype={getattr(out, 'dtype', None)}"
                            )
                        autograd_backward(out, grad_bufs[idx])
                        g_in = r_in.grad
                        if (
                            g_in is None
                            or type(g_in) is not tensor_type
                            or not g_in.is_cuda
                            or tuple(g_in.shape) != (nt * topk, h)
                            or g_in.dtype != dt
                        ):
                            raise RuntimeError(
                                f"invalid backward dInput tensor: type={type(g_in)} cuda={getattr(g_in, 'is_cuda', None)} "
                                f"shape={getattr(g_in, 'shape', None)} dtype={getattr(g_in, 'dtype', None)}"
                            )
                        m_copy_(out_bufs[idx], m_detach(out))
                        m_copy_(dinput_bufs[idx], m_detach(g_in))
                        del r_in, out, g_in
                    c_cuda_sync()
                    send_frame({"cmd_nonce": nonce, "ok": True, "count": bank_size})
                except Exception as exc:
                    send_frame(
                        {
                            "cmd_nonce": nonce,
                            "ok": False,
                            "error": f"{type(exc).__name__}: {exc}",
                            "tb": format_exc()[-600:],
                        }
                    )
                finally:
                    parallel_state.set_expert_model_parallel_world_size(None)
                continue

            send_frame({"cmd_nonce": nonce, "ok": False, "error": f"unknown cmd: {cmd!r}"})
    finally:
        close_active_ipc_slab()


if __name__ == "__main__":
    raise SystemExit(main())
