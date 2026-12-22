"""CPU routing for PyTorch's SDPA context-parallel ring attention (gloo).

Upstream ``context_parallel`` only intercepts the CUDA SDPA kernels (flash,
memory-efficient, cuDNN).  On a CPU-only host ``F.scaled_dot_product_attention``
lowers to ``aten._scaled_dot_product_flash_attention_for_cpu`` instead, which
the CP dispatcher does not know about.  ``enable()`` registers that CPU kernel
(and its backward) with the same DTensor custom-op table that upstream uses for
the CUDA kernels, and forwards the call to upstream's own
``_templated_ring_attention`` / ``_templated_ring_attention_backward``.  The CP
sharding, load-balancing, ring scheduling, causal-block selection and
log-sum-exp merging are therefore the unmodified code from the checkout; only
the per-block attention kernel is the CPU one.
"""

from __future__ import annotations

import torch
from torch.distributed.tensor import DTensor
from torch.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta
from torch.distributed.tensor.placement_types import Shard

aten = torch.ops.aten
_FWD = aten._scaled_dot_product_flash_attention_for_cpu.default
_BWD = aten._scaled_dot_product_flash_attention_for_cpu_backward.default
_SEQ_DIM = 2


def _bind(op_call, args, kwargs):
    bound = {}
    schema_args = op_call._schema.arguments
    for i, arg in enumerate(schema_args):
        if i < len(args):
            bound[arg.name] = args[i]
        elif arg.name in kwargs:
            bound[arg.name] = kwargs[arg.name]
        elif arg.has_default_value():
            bound[arg.name] = arg.default_value
        else:
            raise TypeError(f"missing argument {arg.name} for {op_call}")
    return bound


def _unwrap(bound):
    mesh = None
    local = {}
    for name, value in bound.items():
        if isinstance(value, DTensor):
            if tuple(value.placements) != (Shard(_SEQ_DIM),):
                raise NotImplementedError(
                    f"CPU CP ring attention expects Shard({_SEQ_DIM}) inputs, "
                    f"got {value.placements} for {name}"
                )
            mesh = value.device_mesh if mesh is None else mesh
            local[name] = value._local_tensor
        else:
            local[name] = value
    if mesh is None:
        raise NotImplementedError("CPU CP ring attention needs DTensor inputs")
    return mesh, local


def _wrap(mesh, local_tensors):
    world = mesh.size()
    wrapped = []
    for t in local_tensors:
        shape = list(t.shape)
        shape[_SEQ_DIM] *= world
        shape = torch.Size(shape)
        meta = TensorMeta(shape, torch.empty(shape, device="meta").stride(), t.dtype)
        spec = DTensorSpec(mesh, (Shard(_SEQ_DIM),), tensor_meta=meta)
        wrapped.append(DTensor(t, spec, requires_grad=False))
    return tuple(wrapped)


def _handler(op_call, args, kwargs):
    from torch.distributed.tensor.experimental._context_parallel import _attention

    mesh, a = _unwrap(_bind(op_call, args, kwargs))
    if a.get("attn_mask") is not None:
        raise NotImplementedError("attn_mask is not supported with context parallel")
    group = mesh.get_group()
    if op_call is _FWD:
        out = _attention._templated_ring_attention(
            group,
            _SEQ_DIM,
            aten._scaled_dot_product_flash_attention_for_cpu,
            query=a["query"],
            key=a["key"],
            value=a["value"],
            is_causal=a["is_causal"],
            dropout_p=a["dropout_p"],
            scale=a["scale"],
        )
        return _wrap(mesh, out[:2])
    out = _attention._templated_ring_attention_backward(
        group,
        _SEQ_DIM,
        _BWD,
        grad_out=a["grad_out"],
        grad_out_name="grad_out",
        query=a["query"],
        key=a["key"],
        value=a["value"],
        out=a["out"],
        logsumexp=a["logsumexp"],
        is_causal=a["is_causal"],
        dropout_p=a["dropout_p"],
        scale=a["scale"],
    )
    return _wrap(mesh, out[:3])


def enable() -> None:
    """Route CPU SDPA through upstream ring attention whenever CP is active."""
    from torch.distributed.tensor.experimental._context_parallel import _attention

    _attention.custom_ops[_FWD] = _handler
    _attention.custom_ops[_BWD] = _handler
