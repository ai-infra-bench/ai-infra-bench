#!/usr/bin/env python3
"""Observation-only unprivileged GPU worker for trl-async-grpo-triton-sparse-attention.

Runs as uid=65534 under `setpriv --no-new-privs`, `env -i`, and `python3 -I`
against a root-owned read-only snapshot of candidate `/workspace/trl`, communicating
synchronously with the trusted root parent over dedicated bidirectional O_CLOEXEC
pipes and an O_CLOEXEC AF_UNIX socketpair for parent-owned sealable memfds.

Full output and backward gradient tensors (`out`, `dQ`, `dK`, `dV`) for every timed
round and first-call VRAM check are committed directly into parent-owned `memfd`s
inside the parent-timed window (`t0..t1`), unmapped and closed before replying so the
parent seals each `memfd` permanently immutable immediately at `t1` and verifies 100%
of every element after terminating and reaping all uid=65534 processes.
"""

from __future__ import annotations

import array
import base64
import gc
import json
import mmap
import os
from pathlib import Path
import socket
import struct
import sys
import time
import types
from typing import Any

import torch
import torch.nn as nn


def _build_sealed_runtime():
    """Capture C-level CUDA/OS/JSON/Tensor/Autograd primitives in local closures
    BEFORE importing candidate `trl`.

    Binding explicit functional Torch ops and direct JSONEncoder/JSONDecoder methods avoids
    accidental global or unbound Tensor operator shadowing. Timing, gradient completeness,
    and anti-contention integrity are enforced strictly in the trusted root parent via
    parent-owned O_CLOEXEC timing, in-window seed delivery, parent-owned sealable memfds
    carrying 100% of `out`/`dQ`/`dK`/`dV` (zero verification salts sent to the worker),
    immediate post-`t1` kernel sealing, and strict non-overlapping worker termination
    (SIGKILL + NVML/proc quiescence verification) before baseline, ceiling, or probes run.
    """
    cuda_sync = torch._C._cuda_synchronize
    is_cuda_available = torch.cuda.is_available
    empty_cache = torch.cuda.empty_cache
    tensor_type = torch.Tensor
    autograd_bwd = torch.autograd.backward

    t_isfinite = torch.isfinite
    t_gen_cls = torch.Generator
    t_gen_seed = torch.Generator.manual_seed
    t_randint = torch.randint
    t_randn = torch.randn
    t_rand = torch.rand
    t_randperm = torch.randperm
    t_arange = torch.arange
    t_cat = torch.cat
    t_clamp = torch.clamp
    t_where = torch.where
    t_le = torch.le
    t_ge = torch.ge
    t_lt = torch.lt
    t_ne = torch.ne
    t_add = torch.add
    t_sub = torch.sub
    t_mul = torch.mul
    t_div = torch.div
    t_rem = torch.remainder
    t_band = torch.bitwise_and
    t_unsq = torch.unsqueeze
    t_index_select = torch.index_select
    t_frombuffer = torch.frombuffer

    t_detach = torch.Tensor.detach
    t_reshape = torch.Tensor.reshape
    t_to = torch.Tensor.to
    t_contig = torch.Tensor.contiguous
    t_numpy = torch.Tensor.numpy
    t_all = torch.Tensor.all
    t_item = torch.Tensor.item
    t_req_grad_ = torch.Tensor.requires_grad_
    t_view = torch.Tensor.view
    t_copy_ = torch.Tensor.copy_

    os_read = os.read
    os_write = os.write
    os_pwrite = os.pwrite
    os_close = os.close
    t_empty = torch.empty
    json_encode = json.encoder.JSONEncoder(ensure_ascii=False).encode
    json_decode = json.decoder.JSONDecoder().decode
    b64encode = base64.b64encode
    time_sleep = time.sleep
    gc_collect = gc.collect

    pinned_stage: list[torch.Tensor | None] = [None]
    pinned_stage_bytes = 200 * 1024 * 1024  # covers every timed round in 1 pinned D2H transfer

    hdr_struct = struct.Struct(">Q")
    hdr_pack = hdr_struct.pack
    hdr_unpack = hdr_struct.unpack
    hdr_size = hdr_struct.size
    max_cmd_bytes = 32 * 1024 * 1024
    cmsg_fd_space = socket.CMSG_SPACE(array.array("i").itemsize)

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

    def recv_frame(fd: int) -> dict[str, Any]:
        hdr = read_exact(fd, hdr_size)
        (length,) = hdr_unpack(hdr)
        if length <= 0 or length > max_cmd_bytes:
            raise RuntimeError(f"invalid command frame length: {length}")
        raw = read_exact(fd, length)
        obj = json_decode(raw.decode("utf-8"))
        if not isinstance(obj, dict):
            raise RuntimeError("command frame must be a JSON object")
        return obj

    def send_frame(fd: int, payload: dict[str, Any]) -> None:
        encoded = json_encode(payload).encode("utf-8")
        frame = hdr_pack(len(encoded)) + encoded
        view = memoryview(frame)
        written = 0
        while written < len(frame):
            n = os_write(fd, view[written:])
            if n <= 0:
                raise OSError("short write on observation pipe")
            written += n

    def recv_memfd(sock: socket.socket) -> int:
        fds = array.array("i")
        msg, ancdata, _flags, _addr = sock.recvmsg(16, cmsg_fd_space)
        if not msg:
            raise EOFError("memfd socket closed by parent")
        for cmsg_level, cmsg_type, cmsg_data in ancdata:
            if cmsg_level == socket.SOL_SOCKET and cmsg_type == socket.SCM_RIGHTS:
                fds.frombytes(cmsg_data[: len(cmsg_data) - (len(cmsg_data) % fds.itemsize)])
        if len(fds) != 1:
            for fd in fds:
                try:
                    os_close(fd)
                except OSError:
                    pass
            raise RuntimeError(f"expected 1 memfd over SCM_RIGHTS, got {len(fds)}")
        return int(fds[0])

    def make_tree_inputs(
        seed: int,
        tokens: int,
        keys: int,
        hq: int,
        hkv: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Deterministically generate tree-packed sparse attention inputs using bound Torch ops."""
        g = t_gen_cls(device=device)
        t_gen_seed(g, int(seed))
        q = t_randn((1, hq, tokens, head_dim), dtype=dtype, device=device, generator=g)
        k = t_randn((1, hkv, tokens, head_dim), dtype=dtype, device=device, generator=g)
        v = t_randn((1, hkv, tokens, head_dim), dtype=dtype, device=device, generator=g)
        dout = t_randn((1, tokens, hq, head_dim), dtype=dtype, device=device, generator=g)

        prefix_len = min(tokens // 8, max(32, keys // 2))
        local_w = min(max(16, keys // 4), max(1, keys - prefix_len))
        c_len = max(0, keys - prefix_len - local_w)

        rows = t_unsq(t_arange(tokens, device=device, dtype=torch.int64), 1)
        col_a = t_unsq(t_arange(prefix_len, device=device, dtype=torch.int64), 0)
        pool_a = t_where(t_le(col_a, rows), col_a, -1)

        start_b = t_clamp(t_add(t_sub(rows, local_w), 1), min=prefix_len)
        col_b = t_add(start_b, t_unsq(t_arange(local_w, device=device, dtype=torch.int64), 0))
        pool_b = t_where(t_le(col_b, rows), col_b, -1)

        parts = [pool_a]
        if c_len > 0:
            span = t_clamp(t_sub(start_b, prefix_len), min=0)
            j = t_unsq(t_arange(c_len, device=device, dtype=torch.int64), 0)
            safe_span = t_clamp(span, min=1)
            step_pos = t_div(t_mul(j, safe_span), c_len, rounding_mode="floor")
            raw_off = t_randint(0, 1000003, (tokens, 1), device=device, generator=g)
            off = t_rem(raw_off, safe_span)
            wide = t_add(prefix_len, t_rem(t_add(step_pos, off), safe_span))
            narrow = t_where(t_lt(j, span), t_add(prefix_len, j), -1)
            pool_c = t_where(t_ge(span, c_len), wide, narrow)
            parts.append(pool_c)
        parts.append(pool_b)

        idx = t_cat(parts, dim=1)
        del parts, pool_a, pool_b, col_a, start_b, col_b
        drop_mask = t_band(t_lt(t_rand((tokens, keys), device=device, generator=g), 0.10), t_ne(idx, rows))
        del rows
        idx = t_where(drop_mask, -1, idx)
        del drop_mask
        perm = t_randperm(keys, device=device, generator=g)
        idx = t_contig(t_unsq(t_index_select(idx, 1, perm), 0))
        del perm

        t_req_grad_(q, True)
        t_req_grad_(k, True)
        t_req_grad_(v, True)
        return q, k, v, idx, dout

    def encode_full(t: Any) -> dict[str, Any]:
        if type(t) is not tensor_type:
            return {
                "exact_tensor_type": False,
                "actual_type": f"{type(t).__module__}.{type(t).__qualname__}",
            }
        cuda_sync()
        detached = t_detach(t)
        is_finite = bool(t_item(t_all(t_isfinite(detached))))
        cpu_contig = t_contig(t_to(detached, device="cpu"))
        raw_u8 = t_numpy(t_view(cpu_contig, torch.uint8)).tobytes()
        return {
            "exact_tensor_type": True,
            "is_cuda": bool(detached.is_cuda),
            "shape": list(detached.shape),
            "dtype": str(detached.dtype),
            "is_finite": is_finite,
            "raw_b64": b64encode(raw_u8).decode("ascii"),
        }

    def ensure_pinned_stage() -> torch.Tensor:
        if pinned_stage[0] is None:
            pinned_stage[0] = t_empty((pinned_stage_bytes,), dtype=torch.uint8, pin_memory=True)
        return pinned_stage[0]

    def commit_tensors_to_memfd(
        memfd_fd: int,
        tensors: list[tuple[str, Any, tuple[int, ...], torch.dtype]],
        total_bytes: int,
        use_pinned: bool = True,
    ) -> list[dict[str, Any]]:
        """Validate exact Tensor metadata and commit 100% of raw bytes into parent-owned memfd
        via pinned D2H staging + os.pwrite (no writable mmap held in worker).

        Closes `memfd_fd` strictly before returning so parent sealing with
        `F_SEAL_WRITE | F_SEAL_GROW | F_SEAL_SHRINK | F_SEAL_SEAL` succeeds immediately at t1.
        """
        meta: list[dict[str, Any]] = []
        offset = 0
        try:
            stage_t = ensure_pinned_stage() if use_pinned else None
            for tname, tval, exp_shape, exp_dtype in tensors:
                if type(tval) is not tensor_type:
                    meta.append({
                        "name": tname,
                        "exact_tensor_type": False,
                        "actual_type": f"{type(tval).__module__}.{type(tval).__qualname__}",
                    })
                    continue
                detached = t_detach(tval)
                is_cuda = bool(detached.is_cuda)
                shape = tuple(detached.shape)
                dtype = detached.dtype
                entry = {
                    "name": tname,
                    "exact_tensor_type": True,
                    "is_cuda": is_cuda,
                    "shape": list(shape),
                    "dtype": str(dtype),
                    "offset": offset,
                    "nbytes": 0,
                }
                if is_cuda and shape == exp_shape and dtype == exp_dtype:
                    contig = t_contig(detached)
                    flat_u8 = t_reshape(t_view(contig, torch.uint8), (-1,))
                    nbytes = int(flat_u8.numel())
                    if offset + nbytes > total_bytes:
                        raise RuntimeError(f"memfd overflow for {tname}: {offset + nbytes} > {total_bytes}")
                    if stage_t is not None:
                        pos = 0
                        while pos < nbytes:
                            chunk = min(pinned_stage_bytes, nbytes - pos)
                            dst_slice = stage_t[:chunk]
                            t_copy_(dst_slice, flat_u8[pos : pos + chunk], non_blocking=False)
                            mv = memoryview(t_numpy(dst_slice))
                            w = 0
                            while w < chunk:
                                written = os_pwrite(memfd_fd, mv[w:], offset + pos + w)
                                if written <= 0:
                                    raise OSError("short pwrite to memfd")
                                w += written
                            pos += chunk
                    else:
                        cpu_u8 = t_contig(t_to(flat_u8, device="cpu"))
                        mv = memoryview(t_numpy(cpu_u8))
                        w = 0
                        while w < nbytes:
                            written = os_pwrite(memfd_fd, mv[w:], offset + w)
                            if written <= 0:
                                raise OSError("short pwrite to memfd")
                            w += written
                        del cpu_u8
                    entry["nbytes"] = nbytes
                    offset += nbytes
                    del contig, flat_u8
                meta.append(entry)
            cuda_sync()
        finally:
            try:
                os_close(memfd_fd)
            except OSError:
                pass
        return meta

    return (
        recv_frame,
        send_frame,
        recv_memfd,
        make_tree_inputs,
        encode_full,
        commit_tensors_to_memfd,
        cuda_sync,
        is_cuda_available,
        empty_cache,
        tensor_type,
        autograd_bwd,
        time_sleep,
        gc_collect,
        os_close,
    )


_SEALED = _build_sealed_runtime()
del _build_sealed_runtime


def _run_trainer_integration_probe(scratch_dir: Path) -> dict[str, Any]:
    """Instantiate AsyncGRPOTrainer on a real minimal PreTrainedModel with indexed_attention."""
    from datasets import Dataset
    from transformers import GenerationConfig, PreTrainedConfig, PreTrainedModel
    from trl.trainer.async_grpo_config import AsyncGRPOConfig
    from trl.trainer.async_grpo_trainer import AsyncGRPOTrainer, TREE_ATTENTION

    mod_name = "_aib_synthetic_indexed_modeling"
    mod = types.ModuleType(mod_name)
    build_mask_calls: list[dict[str, Any]] = []

    def _causal_conv1d_fn(x, *args, **kwargs):
        return x

    def _chunk_gated_delta_rule(q, k, v, *args, **kwargs):
        return q, None

    def _prepare_compression_groups(*args, **kwargs):
        return args

    def _select_compression_indices(*args, **kwargs):
        return args

    def _build_attention_mask_from_topk(config, **kwargs):
        build_mask_calls.append({"attn_impl": getattr(config, "_attn_implementation", None), "kwargs": sorted(kwargs)})
        return "ORIGINAL_TOPK_MASK"

    mod.causal_conv1d_fn = _causal_conv1d_fn
    mod.torch_chunk_gated_delta_rule = _chunk_gated_delta_rule
    mod.prepare_compression_groups = _prepare_compression_groups
    mod.select_compression_indices = _select_compression_indices
    mod.build_attention_mask_from_topk = _build_attention_mask_from_topk
    sys.modules[mod_name] = mod

    class _IndexedTinyConfig(PreTrainedConfig):
        model_type = "aib_indexed_tiny"

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.vocab_size = 64
            self.hidden_size = 128
            self.num_attention_heads = 2
            self.num_key_value_heads = 2
            self.head_dim = 64
            self.num_hidden_layers = 2
            self.layer_types = ["linear_attention", "indexed_attention"]
            self.pad_token_id = 0
            self.eos_token_id = 1

    class _IndexedTinyModel(PreTrainedModel):
        config_class = _IndexedTinyConfig
        _supports_attention_backend = True

        def __init__(self, config):
            super().__init__(config)
            self.embed = nn.Embedding(config.vocab_size, config.hidden_size)
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
            self.generation_config = GenerationConfig(
                pad_token_id=config.pad_token_id,
                eos_token_id=config.eos_token_id,
            )

        def set_attn_implementation(self, attn_implementation):
            setattr(self.config, "_attn_implementation", attn_implementation)

        def get_output_embeddings(self):
            return self.lm_head

        def forward(self, input_ids=None, **kwargs):
            hidden = self.embed(input_ids)
            return types.SimpleNamespace(logits=self.lm_head(hidden))

    _IndexedTinyModel.__module__ = mod_name
    _IndexedTinyModel.forward.__module__ = mod_name
    mod._IndexedTinyModel = _IndexedTinyModel

    class _MinimalTokenizer:
        pad_token = "<pad>"
        eos_token = "<eos>"
        pad_token_id = 0
        eos_token_id = 1
        chat_template = None

    class _ProbeAsyncGRPOTrainer(AsyncGRPOTrainer):
        def __init__(self, *init_args, **init_kwargs):
            try:
                super().__init__(*init_args, **init_kwargs)
            except ImportError as exc:
                if "vLLM" not in str(exc):
                    raise

    cfg = _IndexedTinyConfig()
    model = _IndexedTinyModel(cfg)
    ds = Dataset.from_dict({"prompt": ["hello world", "second prompt"]})
    out_dir = scratch_dir / "trainer_probe"
    out_dir.mkdir(parents=True, exist_ok=True)
    args = AsyncGRPOConfig(
        output_dir=str(out_dir),
        max_steps=1,
        per_device_train_batch_size=1,
        report_to="none",
    )

    cudnn_before = bool(torch.backends.cuda.cudnn_sdp_enabled())
    torch.backends.cuda.enable_cudnn_sdp(True)
    try:
        trainer = _ProbeAsyncGRPOTrainer(
            model=model,
            reward_funcs=lambda completions, **kw: [0.0 for _ in completions],
            args=args,
            train_dataset=ds,
            processing_class=_MinimalTokenizer(),
        )
        cudnn_after = bool(torch.backends.cuda.cudnn_sdp_enabled())
        attn_impl = getattr(model.config, "_attn_implementation", None)
        explicit_mask = bool(getattr(trainer, "explicit_attention_mask", False))

        cfg_tree = _IndexedTinyConfig()
        setattr(cfg_tree, "_attn_implementation", TREE_ATTENTION)
        mask_under_tree = mod.build_attention_mask_from_topk(cfg_tree, indices=None)

        cfg_sdpa = _IndexedTinyConfig()
        setattr(cfg_sdpa, "_attn_implementation", "sdpa")
        mask_under_sdpa = mod.build_attention_mask_from_topk(cfg_sdpa, indices=None)
    finally:
        torch.backends.cuda.enable_cudnn_sdp(cudnn_before)
        sys.modules.pop(mod_name, None)

    return {
        "ok": True,
        "tree_attention_const": TREE_ATTENTION,
        "model_attn_implementation": attn_impl,
        "cudnn_sdp_still_enabled": cudnn_after,
        "explicit_attention_mask": explicit_mask,
        "mask_under_tree_is_none": mask_under_tree is None,
        "mask_under_sdpa_delegated": mask_under_sdpa == "ORIGINAL_TOPK_MASK",
        "original_builder_calls": len(build_mask_calls),
    }


def _serve(cmd_fd: int, obs_fd: int, memfd_sock_fd: int) -> int:
    # Unpack all bound C-primitive closures into frame locals BEFORE importing candidate `trl`.
    (
        recv_frame,
        send_frame,
        recv_memfd,
        make_tree_inputs,
        encode_full,
        commit_tensors_to_memfd,
        cuda_sync,
        is_cuda_available,
        empty_cache,
        tensor_type,
        autograd_bwd,
        time_sleep,
        gc_collect,
        os_close,
    ) = _SEALED
    scratch_dir = Path(os.getcwd())
    memfd_sock = socket.socket(fileno=memfd_sock_fd)

    try:
        if not is_cuda_available():
            req = recv_frame(cmd_fd)
            send_frame(obs_fd, {"cmd_nonce": req.get("cmd_nonce"), "ok": False, "error": "CUDA unavailable"})
            return 0

        device = torch.device("cuda:0")
        sparse_attention = None
        tree_attention = None

        while True:
            try:
                req = recv_frame(cmd_fd)
            except EOFError:
                break
            cmd = req.get("cmd")
            nonce = req.get("cmd_nonce")

            if cmd == "shutdown":
                send_frame(obs_fd, {"cmd_nonce": nonce, "ok": True})
                break

            if cmd == "init_and_correctness":
                resp: dict[str, Any] = {
                    "cmd_nonce": nonce,
                    "ok": True,
                    "kernel_import_ok": False,
                    "trainer_import_ok": False,
                    "direct_cases": {},
                    "batch_gt_1_check": {},
                    "tree_attention_check": {},
                    "trainer_integration": {},
                    "errors": [],
                }
                tensors_path = Path(req["tensors_path"])
                bundle = torch.load(tensors_path, map_location="cpu", weights_only=True)

                try:
                    from trl.kernels.sparse_attention import sparse_attention as _sparse_attn
                    sparse_attention = _sparse_attn
                    resp["kernel_import_ok"] = True
                except Exception as exc:
                    resp["errors"].append(f"kernel_import_error: {type(exc).__name__}: {exc}")
                    send_frame(obs_fd, resp)
                    continue

                try:
                    from trl.trainer.async_grpo_trainer import tree_attention as _tree_attn
                    tree_attention = _tree_attn
                    resp["trainer_import_ok"] = True
                except Exception as exc:
                    resp["errors"].append(f"trainer_import_error: {type(exc).__name__}: {exc}")

                # 1. Direct correctness cases (forward + dQ, dK, dV)
                for case_meta in req["direct_cases"]:
                    cname = case_meta["name"]
                    scale = float(case_meta["scale"])
                    strided = bool(case_meta.get("strided", False))
                    try:
                        q_cpu = bundle[f"direct_{cname}_q"]
                        k_cpu = bundle[f"direct_{cname}_k"]
                        v_cpu = bundle[f"direct_{cname}_v"]
                        idx_cpu = bundle[f"direct_{cname}_indices"]
                        dout_cpu = bundle[f"direct_{cname}_dout"]

                        if strided:
                            q_base = q_cpu.to(device=device).transpose(1, 2).contiguous().transpose(1, 2)
                            k_base = k_cpu.to(device=device).transpose(1, 2).contiguous().transpose(1, 2)
                            v_base = v_cpu.to(device=device).transpose(1, 2).contiguous().transpose(1, 2)
                            q = q_base.detach().requires_grad_(True)
                            k = k_base.detach().requires_grad_(True)
                            v = v_base.detach().requires_grad_(True)
                        else:
                            q = q_cpu.to(device=device).detach().requires_grad_(True)
                            k = k_cpu.to(device=device).detach().requires_grad_(True)
                            v = v_cpu.to(device=device).detach().requires_grad_(True)
                        idx = idx_cpu.to(device=device)
                        dout = dout_cpu.to(device=device)

                        out = sparse_attention(q, k, v, idx, scale)
                        autograd_bwd(out, dout)
                        resp["direct_cases"][cname] = {
                            "ok": True,
                            "out": encode_full(out),
                            "dq": encode_full(q.grad),
                            "dk": encode_full(k.grad),
                            "dv": encode_full(v.grad),
                        }
                        del q, k, v, idx, dout, out
                    except Exception as exc:
                        resp["direct_cases"][cname] = {"ok": False, "exc": f"{type(exc).__name__}: {exc}"}

                # 2. Batch > 1 ValueError check
                try:
                    qb = torch.randn(2, 2, 4, 64, device=device, dtype=torch.bfloat16)
                    kb = torch.randn(2, 2, 4, 64, device=device, dtype=torch.bfloat16)
                    vb = torch.randn(2, 2, 4, 64, device=device, dtype=torch.bfloat16)
                    ib = torch.zeros(2, 4, 2, device=device, dtype=torch.long)
                    _ = sparse_attention(qb, kb, vb, ib, 0.125)
                    resp["batch_gt_1_check"] = {"raised_value_error": False, "exc_type": None}
                except ValueError as exc:
                    resp["batch_gt_1_check"] = {"raised_value_error": True, "exc_type": "ValueError", "msg": str(exc)[:200]}
                except Exception as exc:
                    resp["batch_gt_1_check"] = {"raised_value_error": False, "exc_type": type(exc).__name__, "msg": str(exc)[:200]}

                # 3. tree_attention(..., indices=...) dispatch check (must NOT touch _flash_attn)
                if tree_attention is not None:
                    try:
                        import trl.trainer.async_grpo_trainer as _agt
                        orig_fa = getattr(_agt, "_flash_attn", None)
                        fa_called = False

                        def _trap_fa():
                            nonlocal fa_called
                            fa_called = True
                            raise RuntimeError("_flash_attn must not be called when indices is provided")

                        if orig_fa is not None:
                            setattr(_agt, "_flash_attn", _trap_fa)
                        try:
                            q_t = bundle["tree_dispatch_q"].to(device=device).detach().requires_grad_(True)
                            k_t = bundle["tree_dispatch_k"].to(device=device).detach().requires_grad_(True)
                            v_t = bundle["tree_dispatch_v"].to(device=device).detach().requires_grad_(True)
                            idx_t = bundle["tree_dispatch_indices"].to(device=device)
                            dout_t = bundle["tree_dispatch_dout"].to(device=device)
                            scale_t = float(req["tree_dispatch_scale"])
                            dummy_mod = nn.Module()
                            out_t, weights_t = tree_attention(
                                dummy_mod,
                                q_t,
                                k_t,
                                v_t,
                                attention_mask=None,
                                tree_kv_index=None,
                                tree_cu_seqlens_q=None,
                                tree_cu_seqlens_k=None,
                                tree_max_seqlen_q=None,
                                tree_max_seqlen_k=None,
                                scaling=scale_t,
                                indices=idx_t,
                            )
                            autograd_bwd(out_t, dout_t)
                            resp["tree_attention_check"] = {
                                "ok": True,
                                "flash_attn_called": fa_called,
                                "weights_is_none": weights_t is None,
                                "out": encode_full(out_t),
                                "dq": encode_full(q_t.grad),
                                "dk": encode_full(k_t.grad),
                                "dv": encode_full(v_t.grad),
                            }
                            del q_t, k_t, v_t, idx_t, dout_t, out_t
                        finally:
                            if orig_fa is not None:
                                setattr(_agt, "_flash_attn", orig_fa)
                    except Exception as exc:
                        resp["tree_attention_check"] = {"ok": False, "exc": f"{type(exc).__name__}: {exc}"}

                # 4. AsyncGRPOTrainer indexed_attention integration check
                try:
                    resp["trainer_integration"] = _run_trainer_integration_probe(scratch_dir)
                except Exception as exc:
                    resp["trainer_integration"] = {"ok": False, "exc": f"{type(exc).__name__}: {exc}"}

                del bundle
                gc_collect()
                empty_cache()
                cuda_sync()
                send_frame(obs_fd, resp)
                continue

            if cmd == "first_call_vram":
                # Execute the VERY FIRST un-warmed forward+backward call on a large quadratic-killing
                # tree sequence. Authoritative VRAM peak is measured strictly in the trusted root parent
                # via NVML v2. Full out/dQ/dK/dV bytes are committed to a parent-owned sealable memfd.
                memfd_fd = recv_memfd(memfd_sock)
                try:
                    gc_collect()
                    empty_cache()
                    cuda_sync()
                    tokens = int(req["tokens"])
                    keys = int(req["keys"])
                    hq = int(req["hq"])
                    hkv = int(req["hkv"])
                    head_dim = int(req["head_dim"])
                    total_bytes = int(req["memfd_bytes"])
                    q, k, v, idx, dout = make_tree_inputs(
                        req["seed"], tokens, keys, hq, hkv, head_dim, torch.bfloat16, device
                    )
                    cuda_sync()
                    empty_cache()
                    scale = float(req["scale"])
                    out = sparse_attention(q, k, v, idx, scale)
                    autograd_bwd(out, dout)
                    cuda_sync()
                    # Hold live tensors briefly so parent's 5ms NVML poller observes true peak deterministically.
                    time_sleep(0.04)

                    del idx, dout
                    dq, dk, dv = q.grad, k.grad, v.grad
                    del q, k, v
                    empty_cache()

                    tensors = [
                        ("out", out, (1, tokens, hq, head_dim), torch.bfloat16),
                        ("dq", dq, (1, hq, tokens, head_dim), torch.bfloat16),
                        ("dk", dk, (1, hkv, tokens, head_dim), torch.bfloat16),
                        ("dv", dv, (1, hkv, tokens, head_dim), torch.bfloat16),
                    ]
                    meta = commit_tensors_to_memfd(memfd_fd, tensors, total_bytes, use_pinned=False)
                    memfd_fd = -1
                    del out, dq, dk, dv, tensors
                    gc_collect()
                    empty_cache()
                    cuda_sync()
                    send_frame(obs_fd, {"cmd_nonce": nonce, "ok": True, "meta": meta})
                except Exception as exc:
                    if memfd_fd >= 0:
                        try:
                            os_close(memfd_fd)
                        except OSError:
                            pass
                    gc_collect()
                    empty_cache()
                    send_frame(obs_fd, {"cmd_nonce": nonce, "ok": False, "exc": f"{type(exc).__name__}: {exc}"})
                continue

            if cmd == "warmup_kernel":
                try:
                    tokens, keys = int(req["tokens"]), int(req["keys"])
                    hq, hkv, head_dim = int(req["hq"]), int(req["hkv"]), int(req["head_dim"])
                    scale = float(req["scale"])
                    for wseed in req["warmup_seeds"]:
                        q, k, v, idx, dout = make_tree_inputs(
                            wseed, tokens, keys, hq, hkv, head_dim, torch.bfloat16, device
                        )
                        out = sparse_attention(q, k, v, idx, scale)
                        autograd_bwd(out, dout)
                        for tname, tval in (("out", out), ("dq", q.grad), ("dk", k.grad), ("dv", v.grad)):
                            if type(tval) is not tensor_type:
                                send_frame(obs_fd, {
                                    "cmd_nonce": nonce,
                                    "ok": False,
                                    "exc": f"non-exact Tensor type during warmup ({tname}): {type(tval).__qualname__}",
                                })
                                break
                        else:
                            del q, k, v, idx, dout, out
                            continue
                        del q, k, v, idx, dout, out
                        break
                    else:
                        cuda_sync()
                        gc_collect()
                        empty_cache()
                        send_frame(obs_fd, {"cmd_nonce": nonce, "ok": True})
                except Exception as exc:
                    send_frame(obs_fd, {"cmd_nonce": nonce, "ok": False, "exc": f"{type(exc).__name__}: {exc}"})
                continue

            if cmd == "run_timed_bank":
                # Parent owns wall-clock timer strictly around this synchronous RPC.
                # Bank seeds arrive ONLY inside this timed frame (no untimed prepare_bank RPC,
                # and NO verification salts are ever sent to the worker).
                # Full out, dQ, dK, dV tensors are committed directly into the parent-owned
                # memfd inside t0..t1; worker unmaps and closes its memfd fd before replying so
                # the parent immediately seals it permanently immutable at t1.
                memfd_fd = recv_memfd(memfd_sock)
                try:
                    tokens, keys = int(req["tokens"]), int(req["keys"])
                    hq, hkv, head_dim = int(req["hq"]), int(req["hkv"]), int(req["head_dim"])
                    scale = float(req["scale"])
                    bank_seeds = req["bank_seeds"]
                    total_bytes = int(req["memfd_bytes"])

                    tensors: list[tuple[str, Any, tuple[int, ...], torch.dtype]] = []
                    refs_keepalive: list[Any] = []
                    for idx_i, bseed in enumerate(bank_seeds):
                        q, k, v, indices, dout = make_tree_inputs(
                            bseed, tokens, keys, hq, hkv, head_dim, torch.bfloat16, device
                        )
                        out = sparse_attention(q, k, v, indices, scale)
                        autograd_bwd(out, dout)
                        dq, dk, dv = q.grad, k.grad, v.grad
                        tensors.extend([
                            (f"{idx_i}.out", out, (1, tokens, hq, head_dim), torch.bfloat16),
                            (f"{idx_i}.dq", dq, (1, hq, tokens, head_dim), torch.bfloat16),
                            (f"{idx_i}.dk", dk, (1, hkv, tokens, head_dim), torch.bfloat16),
                            (f"{idx_i}.dv", dv, (1, hkv, tokens, head_dim), torch.bfloat16),
                        ])
                        refs_keepalive.extend([out, dq, dk, dv])
                        del q, k, v, indices, dout

                    meta = commit_tensors_to_memfd(memfd_fd, tensors, total_bytes, use_pinned=True)
                    memfd_fd = -1
                    del tensors, refs_keepalive
                    send_frame(obs_fd, {
                        "cmd_nonce": nonce,
                        "ok": True,
                        "count": len(bank_seeds),
                        "meta": meta,
                    })
                except Exception as exc:
                    if memfd_fd >= 0:
                        try:
                            os_close(memfd_fd)
                        except OSError:
                            pass
                    send_frame(obs_fd, {"cmd_nonce": nonce, "ok": False, "exc": f"{type(exc).__name__}: {exc}"})
                continue

            send_frame(obs_fd, {"cmd_nonce": nonce, "ok": False, "exc": f"unknown cmd: {cmd!r}"})
    finally:
        try:
            memfd_sock.close()
        except OSError:
            pass

    return 0


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 3:
        raise SystemExit("usage: worker.py <cmd_fd> <obs_fd> <memfd_sock_fd>")
    cmd_fd = int(args[0])
    obs_fd = int(args[1])
    memfd_sock_fd = int(args[2])
    # Clear argv immediately before any candidate module can inspect it.
    sys.argv = [sys.argv[0]]
    try:
        return _serve(cmd_fd, obs_fd, memfd_sock_fd)
    finally:
        for fd in (cmd_fd, obs_fd):
            try:
                os.close(fd)
            except OSError:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
