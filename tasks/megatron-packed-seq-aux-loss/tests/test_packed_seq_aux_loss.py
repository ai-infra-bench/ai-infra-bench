"""Run the production packing and Megatron layer forward/backward paths.

Connects to the root broker socket, completes the pre-import handshake, seals
socket/JSON handles inside a local closure, installs an irremovable audit hook,
disables NGC PyTorch eager native-DSL JIT overrides (`torch._native`) so
standard ATen CUDA kernels execute without CuTeDSL/ctypes JIT compilation,
and scrubs __main__.__dict__ BEFORE importing any candidate module from Megatron.
Each rank receives ONLY its own rank-local hidden vectors from the root broker
after layout partitioning, and sends reports directly back over the authenticated
root socket (no agent-writable report directory exists).
"""

_CANDIDATE_ROOTS = ("/workspace/Megatron-LM", "/opt/megatron-verifier/src")
_PROTECTED_DIRS = ("/logs/verifier", "/tests")


def _make_audit_hook(
    audit_state: dict,
    candidate_roots: tuple[str, ...] = _CANDIDATE_ROOTS,
    protected_dirs: tuple[str, ...] = _PROTECTED_DIRS,
):
    """Build the strict verifier audit hook.

    Blocks candidate access to protected verifier directories, candidate frame
    inspection, and all ctypes.* calls while candidate execution is active.
    """

    def _audit_hook(event, hook_args):
        if event == "open" and hook_args:
            target = str(hook_args[0])
            for pdir in protected_dirs:
                if target == pdir or target.startswith(pdir + "/"):
                    raise PermissionError(
                        f"candidate access to protected verifier path denied: {target}"
                    )
        elif event in ("sys._getframe", "sys._current_frames"):
            frame = hook_args[0] if hook_args else None
            filename = (
                getattr(getattr(frame, "f_code", None), "co_filename", "")
                if frame is not None
                else ""
            )
            if any(root in filename for root in candidate_roots):
                raise PermissionError(f"candidate frame inspection denied: {event}")
        elif audit_state["active"] and event.startswith("ctypes."):
            raise PermissionError(f"candidate ctypes access denied: {event}")

    return _audit_hook


def _disable_torch_native_jit(torch_mod=None) -> tuple[str, ...]:
    """Disable NGC PyTorch torch._native eager DSL JIT overrides (CuTeDSL/Triton).

    Sets TORCH_DISABLE_NATIVE_JIT=1 before torch import and defensively
    deregisters any already-registered DSL overrides after import so eager ops
    such as index_add_/scatter_add_ execute on standard ATen CUDA kernels
    without invoking CuTeDSL/ctypes JIT compilation while candidate ctypes
    blocking stays 100% strict.
    """
    import os
    import sys

    os.environ["TORCH_DISABLE_NATIVE_JIT"] = "1"
    if torch_mod is None:
        return ()

    native_mod = sys.modules.get("torch._native") or getattr(torch_mod, "_native", None)
    if native_mod is None:
        return ()

    deregistered: list[str] = []
    dsl_registry_mod = sys.modules.get("torch._native.dsl_registry") or getattr(
        native_mod, "dsl_registry", None
    )
    dsl_reg = getattr(dsl_registry_mod, "dsl_registry", None)
    if dsl_reg is not None and hasattr(dsl_reg, "list_all_dsls") and hasattr(dsl_reg, "get_dsl_module"):
        for dsl_name in dsl_reg.list_all_dsls():
            dsl_mod = dsl_reg.get_dsl_module(dsl_name)
            deregister = getattr(dsl_mod, "deregister_op_overrides", None)
            if callable(deregister):
                deregister()
                deregistered.append(str(dsl_name))

    for util_name, dsl_name in (("cutedsl_utils", "cutedsl"), ("triton_utils", "triton")):
        if dsl_name in deregistered:
            continue
        util_mod = sys.modules.get(f"torch._native.{util_name}") or getattr(
            native_mod, util_name, None
        )
        deregister = getattr(util_mod, "deregister_op_overrides", None)
        if callable(deregister):
            deregister()
            deregistered.append(dsl_name)

    return tuple(deregistered)


def _bootstrap_and_run():
    import argparse
    import datetime
    import json
    import os
    from pathlib import Path
    import socket
    import struct
    import sys

    json_dumps = json.dumps
    json_loads = json.loads
    struct_pack = struct.pack
    struct_unpack = struct.unpack
    make_audit_hook = _make_audit_hook
    disable_torch_native_jit = _disable_torch_native_jit

    parser = argparse.ArgumentParser()
    parser.add_argument("--tp", type=int, required=True)
    parser.add_argument("--cp", type=int, required=True)
    parser.add_argument("--cp-layout", choices=("zigzag", "contiguous"), default="zigzag")
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--broker-sock", type=Path, required=True)
    parser.add_argument("cases", nargs="+")
    args = parser.parse_args()

    # Load public case metadata (NEVER contains hidden vectors, keys, salts, or references).
    with open(args.inputs, encoding="utf-8") as stream:
        bundle = json.load(stream)
    hidden_size = int(bundle["hidden_size"])
    experts = int(bundle["experts"])
    topk = int(bundle["topk"])
    case_specs = bundle["cases"]

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])

    # Establish pre-import Unix socket connection to the root broker BEFORE any candidate code runs.
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(260.0)
    sock.connect(str(args.broker_sock))

    def _recv_exact(n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = sock.recv(n - len(buf))
            if not chunk:
                raise EOFError("root broker closed connection unexpectedly")
            buf.extend(chunk)
        return bytes(buf)

    def _send_msg(obj: dict) -> None:
        data = json_dumps(obj, separators=(",", ":"), allow_nan=False).encode("utf-8")
        sock.sendall(struct_pack(">I", len(data)) + data)

    def _recv_msg() -> dict:
        (length,) = struct_unpack(">I", _recv_exact(4))
        return json_loads(_recv_exact(length).decode("utf-8"))

    _send_msg({"op": "hello", "rank": rank, "world_size": world_size})
    ack = _recv_msg()
    if ack.get("op") != "hello_ok" or ack.get("rank") != rank:
        raise RuntimeError(f"broker handshake failed: {ack}")

    audit_state = {"active": False}
    sys.addaudithook(make_audit_hook(audit_state))

    # Disable NGC PyTorch eager CuTeDSL/Triton JIT overrides BEFORE importing torch.
    disable_torch_native_jit()

    # Scrub __main__.__dict__ before importing candidate code.
    main_mod = sys.modules.get("__main__")
    if main_mod is not None:
        keep_keys = {"__name__", "__doc__", "__package__", "__spec__", "__builtins__"}
        for key in list(main_mod.__dict__.keys()):
            if key not in keep_keys:
                main_mod.__dict__.pop(key, None)

    import torch
    import torch.distributed as dist

    # Defense-in-depth: deregister any native DSL overrides if torch was pre-imported.
    disable_torch_native_jit(torch)

    from megatron.core import parallel_state
    from megatron.core.context_parallel import get_batches_on_this_cp_rank
    from megatron.core.fusions.fused_bias_dropout import get_bias_dropout_add
    from megatron.core.models.gpt.gpt_layer_specs import get_mlp_module_spec
    from megatron.core.packed_seq_params import PackedSeqParams
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from megatron.core.transformer.moe.moe_utils import (
        clear_aux_losses_tracker,
        get_default_pg_collection,
        get_moe_layer_wise_logging_tracker,
    )
    from megatron.core.transformer.transformer_config import TransformerConfig
    from megatron.core.transformer.transformer_layer import TransformerLayer, TransformerLayerSubmodules

    def make_layer(tp, cp, groups, cp_layout):
        config = TransformerConfig(
            num_layers=1,
            hidden_size=hidden_size,
            num_attention_heads=4,
            tensor_model_parallel_size=tp,
            context_parallel_size=cp,
            linear_cp_layout=cp_layout,
            sequence_parallel=tp > 1,
            num_moe_experts=experts,
            moe_ffn_hidden_size=32,
            moe_router_topk=topk,
            moe_router_load_balancing_type="seq_aux_loss",
            moe_token_dispatcher_type="alltoall",
            moe_aux_loss_coeff=1.0,
            moe_router_dtype="fp64",
            use_cpu_initialization=True,
            add_bias_linear=False,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            bias_dropout_fusion=False,
        )
        submodules = TransformerLayerSubmodules(
            mlp=get_mlp_module_spec(use_te=False, num_experts=experts, moe_grouped_gemm=False),
            mlp_bda=get_bias_dropout_add,
        )
        return TransformerLayer(config, submodules, pg_collection=groups).cuda()

    def token_layout(case, lengths, physical_lengths, tp, groups, device, cp_layout):
        logical_ends = [0]
        physical_ends = [0]
        chunks = []
        for length, physical in zip(lengths, physical_lengths, strict=True):
            start = logical_ends[-1]
            logical_ends.append(start + length)
            physical_ends.append(physical_ends[-1] + physical)
            valid_ids = torch.arange(start + 1, start + length + 1, device=device)
            chunks.append(torch.nn.functional.pad(valid_ids, (0, physical - length)))
        if case in ("unpacked", "unpacked-masked"):
            return torch.stack(chunks, dim=1), None

        logical = torch.tensor(logical_ends, dtype=torch.int32, device=device)
        physical = torch.tensor(physical_ends, dtype=torch.int32, device=device)
        ids = torch.cat(chunks).view(1, -1)
        if case == "fixed-documents":
            logical = torch.tensor([0, 2, 4, 5, 8, 12], dtype=torch.int32, device=device)
        if case in ("fixed", "fixed-documents"):
            return ids.T, PackedSeqParams(
                qkv_format="thd",
                cu_seqlens_q=logical,
                cu_seqlens_kv=logical,
                tokens_per_sample=physical_lengths[0],
            )

        max_length = max(physical_lengths)
        width = None
        if case == "fixed-masked":
            width = physical_lengths[0]
            boundaries = [0, 3, 8, 10, 16, 17, 21, 24]
            assert boundaries[-1] == ids.numel()
            max_length = max(end - start for start, end in zip(boundaries, boundaries[1:]))
            logical = torch.tensor(boundaries, dtype=torch.int32, device=device)
            physical = logical
        elif case == "fixed-padded":
            width = physical_lengths[0]
            first_docs = (2, 4, 1)

            def document_ends(ends):
                boundaries = [0]
                for start, end, first in zip(ends[:-1], ends[1:], first_docs, strict=True):
                    boundaries.extend((start + first, end))
                return boundaries

            boundaries = document_ends(physical_ends)
            max_length = max(end - start for start, end in zip(boundaries, boundaries[1:]))
            logical = torch.tensor(document_ends(logical_ends), dtype=torch.int32, device=device)
            physical = torch.tensor(boundaries, dtype=torch.int32, device=device)

        batch = get_batches_on_this_cp_rank(
            {
                "tokens": ids,
                "labels": None,
                "loss_mask": (ids > 0).long(),
                "position_ids": torch.cat(
                    [torch.arange(size, device=device) for size in physical_lengths]
                ).view(1, -1),
                "attention_mask": None,
                "cu_seqlens": logical.unsqueeze(0),
                "cu_seqlens_padded": physical.unsqueeze(0) if physical_lengths != lengths else None,
                "max_seqlen": torch.tensor([max_length], dtype=torch.int32, device=device),
                "local_cp_size": None,
                "hybrid_cp_group": None,
            },
            tokens_per_sample=width,
            boundary_layout=cp_layout,
            is_hybrid_cp=False,
            cp_group=groups.cp,
            use_per_sequence_balancing=True,
            sequence_parallel=tp > 1,
            tp_group=groups.tp,
            tp_cp_group=groups.tp_cp,
        )
        local_ids = batch.get_batch()["tokens"].reshape(-1, 1)
        if tp > 1:
            local_ids = local_ids.chunk(tp)[groups.tp.rank()]
        return local_ids, batch.get_packed_seq_params()

    def run_case(case, layer, tp, groups, device, cp_layout):
        spec = case_specs[case]
        lengths = tuple(spec["lengths"])
        physical_lengths = tuple(spec["physical_lengths"])
        weight = torch.tensor(spec["weight"], dtype=torch.float32, device=device)
        learning_rate = float(spec["learning_rate"])
        pad_fill = float(spec["pad_fill"])

        # Step 1: Partition token IDs via candidate layout path, then commit local_ids to root broker.
        audit_state["active"] = True
        try:
            ids, packed = token_layout(case, lengths, physical_lengths, tp, groups, device, cp_layout)
        finally:
            audit_state["active"] = False

        ids_list = ids.tolist()
        _send_msg({"op": "layout", "case": case, "rank": rank, "ids": ids_list})
        slice_msg = _recv_msg()
        if slice_msg.get("op") != "hidden_slice" or slice_msg.get("case") != case:
            raise RuntimeError(f"unexpected hidden_slice reply: {slice_msg.get('op')!r}")
        local_token_map = slice_msg["tokens"]

        valid = ids > 0
        inputs = torch.full((*ids.shape, hidden_size), pad_fill, dtype=torch.float32, device=device)
        for r_idx, row in enumerate(ids_list):
            for c_idx, tid in enumerate(row):
                if tid > 0:
                    inputs[r_idx, c_idx] = torch.tensor(
                        local_token_map[str(tid)], dtype=torch.float32, device=device
                    )
        inputs.requires_grad_()

        audit_state["active"] = True
        try:
            router_weight = layer.mlp.router.weight
            with torch.no_grad():
                router_weight.copy_(weight)
            pre_step_router_weight = router_weight.detach().clone().tolist()
            layer.zero_grad(set_to_none=True)
            clear_aux_losses_tracker()
            output, _ = layer(inputs, attention_mask=None, padding_mask=(~valid).T, packed_seq_params=packed)
            output.backward(torch.zeros_like(output))
            actual_loss = get_moe_layer_wise_logging_tracker()["seq_load_balancing_loss"]["values"][0].item()
            local_router_grad = router_weight.grad.detach().clone().tolist()
            dist.all_reduce(router_weight.grad, group=groups.tp_cp)
            torch.optim.SGD([router_weight], lr=learning_rate).step()
        finally:
            audit_state["active"] = False

        report = {
            "case": case,
            "rank": rank,
            "world_size": world_size,
            "ids": ids_list,
            "output_shape": list(output.shape),
            "output_finite": bool(torch.isfinite(output).all()),
            "pre_step_router_weight": pre_step_router_weight,
            "loss": actual_loss,
            "input_grad": inputs.grad.tolist(),
            "router_grad": local_router_grad,
            "updated_router": router_weight.detach().tolist(),
        }
        _send_msg({"op": "report", "case": case, "rank": rank, "report": report})
        rep_ack = _recv_msg()
        if rep_ack.get("op") != "report_ok" or rep_ack.get("case") != case:
            raise RuntimeError(f"broker rejected report for case={case}: {rep_ack}")

    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", timeout=datetime.timedelta(seconds=90))
    try:
        parallel_state.initialize_model_parallel(
            tensor_model_parallel_size=args.tp, context_parallel_size=args.cp
        )
        torch.manual_seed(7381)
        model_parallel_cuda_manual_seed(7381)
        groups = get_default_pg_collection()
        device = torch.device("cuda", torch.cuda.current_device())
        layer = make_layer(args.tp, args.cp, groups, args.cp_layout)
        for case in args.cases:
            run_case(case, layer, args.tp, groups, device, args.cp_layout)
    finally:
        parallel_state.destroy_model_parallel()
        dist.destroy_process_group()
        sock.close()


if __name__ == "__main__":
    _bootstrap_and_run()
